"""Framewright command line."""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import tempfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="framewright", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mcp", help="MCP server on stdio (what Claude Code runs)")
    sub.add_parser("serve", help="run the daemon in the foreground")
    sub.add_parser("start", help="start the daemon in the background")
    sub.add_parser("stop", help="stop the daemon")
    sub.add_parser("status")
    sub.add_parser("open", help="open the live viewer in the browser")
    t0 = sub.add_parser("tools", help="list tools, or show one with its parameters")
    t0.add_argument("name", nargs="?")
    sub.add_parser("doctor", help="check the installation")
    m0 = sub.add_parser("models", help="download AI models ahead of time")
    m0.add_argument("names", nargs="*", help="model names; none = every model a default tool uses")
    k0 = sub.add_parser("key", help="keys of online services (ElevenLabs), kept in the macOS Keychain")
    k1 = k0.add_subparsers(dest="do", required=True)
    k = k1.add_parser("add", help="store a key: paste it when asked, pipe it in, or take it from a .env file")
    k.add_argument("service")
    k.add_argument("--account", default="main", help="a name for it, when there are several")
    k.add_argument("--env-file", help="read the key from this file")
    k.add_argument("--var", help="the variable in that file (default: ELEVENLABS_API_KEY)")
    k1.add_parser("list", help="names of the stored keys")
    for do, text in (("use", "make an account the default"), ("remove", "forget a key")):
        k = k1.add_parser(do, help=text)
        k.add_argument("service")
        k.add_argument("account")
    c = sub.add_parser("call", help="call one tool: fw call project_list '{}'")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}")
    c.add_argument("--images", help="folder for returned pictures; earlier ones there are kept")
    a = ap.parse_args()
    if a.cmd == "key":
        sys.exit(_key(a))
    from .server import client

    if a.cmd == "mcp":
        from .server.stdio import main as m

        m()
    elif a.cmd == "serve":
        from .server.daemon import main as m

        m()
    elif a.cmd == "start":
        print(json.dumps(client.ensure()))
    elif a.cmd == "stop":
        print("stopped" if client.stop() else "not running")
    elif a.cmd == "status":
        print(json.dumps(client.health() or {"running": False}))
    elif a.cmd == "open":
        import webbrowser

        client.ensure()
        webbrowser.open(client.BASE)
    elif a.cmd == "tools":
        client.ensure()
        listed = {t["name"]: t for t in client.request("/api/tools")["tools"]}
        if a.name is None:
            from .server.guide import sentence

            for n, t in listed.items():
                print(f"{n:18s} {sentence(t['description'], 170)}")
        elif a.name in listed:
            print(f"{listed[a.name]['description']}\n\n{json.dumps(listed[a.name]['inputSchema'])}")
        else:
            sys.exit(f"No tool named {a.name}. Tools: {', '.join(listed)}")
    elif a.cmd == "call":
        client.ensure()
        r = client.call(a.tool, json.loads(a.args if a.args != "-" else sys.stdin.read()))
        pictures = any(part["type"] != "text" for part in r["content"])
        folder = Path(a.images or (tempfile.mkdtemp(prefix="fw-") if pictures else "."))
        if pictures:
            folder.mkdir(parents=True, exist_ok=True)
        n = 1 + max((int(m[1]) for q in folder.glob(f"{a.tool}-*") if (m := re.fullmatch(rf"{a.tool}-(\d+)\.(?:png|jpg)", q.name))), default=-1)
        for part in r["content"]:
            if part["type"] == "text":
                print(part["text"])
            else:
                f = folder / f"{a.tool}-{n}.{'png' if 'png' in part['mimeType'] else 'jpg'}"
                f.write_bytes(base64.b64decode(part["data"]))
                print(f"[picture] {f}")
                n += 1
        sys.exit(0 if r["ok"] else 1)
    elif a.cmd == "models":
        from .ai.models import MANIFEST, ensure
        from .ai.registry import tools

        want = a.names or sorted({m for t in tools().values() for m in t.models})
        for n in want:
            print(f"{n} ({MANIFEST[n].mb:.0f} MB) ...", flush=True)
            print(f"  {ensure(n)}")
    elif a.cmd == "doctor":
        from .server.doctor import main as m

        sys.exit(m())


def _key(a: argparse.Namespace) -> int:
    from .core import keys
    from .core.errors import UserError

    try:
        if a.do == "list":
            for n in keys.SERVICES:
                print(f"{n}: {keys.shown(n)}")
        elif a.do == "add":
            s = keys.service(a.service)
            if a.env_file:
                value = keys.from_file(a.env_file, a.var or s.variable)
            elif sys.stdin.isatty():
                import getpass

                value = getpass.getpass(f"{s.title} key (it stays invisible): ")
            else:
                value = sys.stdin.read()
            from .ai import _speech_eleven as eleven

            print(eleven.welcome(a.account, value))
        elif a.do == "use":
            keys.use(a.service, a.account)
            print(f"{a.service}: {keys.shown(a.service)}")
        else:
            keys.remove(a.service, a.account)
            print(f"Removed. {a.service}: {keys.shown(a.service)}")
    except UserError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    main()
