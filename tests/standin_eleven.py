"""A stand-in for ElevenLabs on this Mac, and one for the Keychain. No test ever talks to the real ones."""

from __future__ import annotations

import base64
import io
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

KEY = "sk_standin_0123456789abcdef_never_real"
STEP, LEAD = 0.06, 0.2  # seconds per character, and silence before the first
SR = 44100


def voice(id: str, name: str, gender: str, lang: str, category: str = "professional", rate: float | None = None, **labels: str) -> dict:
    return {"voice_id": id, "name": name, "category": category, "description": f"{name} for ads", "labels": {"gender": gender, "language": lang, "accent": "standard", **labels}, "sharing": {"rate": rate} if rate else None, "verified_languages": []}


VOICES = [
    voice("roIoana0000000000001", "Ioana - Warm Narrator", "female", "ro"),
    voice("roAndrei000000000002", "Andrei", "male", "ro"),
    voice("enSarah0000000000003", "Sarah", "female", "en", "premade"),
    voice("enTwice0000000000004", "Expensive Bill", "male", "en", rate=2.0),
    voice("enBrian0000000000005", "Brian", "male", "en"),
]


def speech(text: str) -> tuple[bytes, dict]:
    """An MP3 that hums on letters and is silent between words, with the time of every character."""
    at = [LEAD + i * STEP for i in range(len(text) + 1)]
    y = np.zeros(int((at[-1] + 0.3) * SR), np.float32)
    for i, c in enumerate(text):
        if c.isalnum():
            a, b = int(at[i] * SR), int(at[i + 1] * SR)
            y[a:b] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(a, b) / SR)
    f = io.BytesIO()
    sf.write(f, y, SR, format="MP3")
    return f.getvalue(), {"characters": list(text), "character_start_times_seconds": at[:-1], "character_end_times_seconds": at[1:]}


class StandIn:
    def __init__(self) -> None:
        self.used, self.limit, self.tier, self.extra = 1000, 30000, "creator", 0
        self.voices = [dict(v) for v in VOICES]
        self.spoken: list[dict] = []  # paid requests that were answered
        self.asked: list[str] = []  # every address
        self.refuse: dict[int, tuple[int, object, dict]] = {}  # number of the paid request -> refusal
        self.gone = False
        self.no_balance = False
        self.count = 0
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: object) -> None:
                pass

            def send(self, status: int, body: object, headers: dict | None = None) -> None:
                b = json.dumps(body).encode()
                self.send_response(status)
                for k, v in {"Content-Type": "application/json", "Content-Length": str(len(b)), **(headers or {})}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(b)

            def allowed(self) -> bool:
                me.asked.append(f"{self.command} {self.path}")
                if self.headers.get("xi-api-key") == KEY:
                    return True
                self.send(401, {"detail": {"type": "authentication_error", "code": "invalid_api_key", "message": f"Invalid API key {self.headers.get('xi-api-key')}", "status": "invalid_api_key"}})
                return False

            def do_GET(self) -> None:
                if not self.allowed():
                    return
                u = urlparse(self.path)
                q = parse_qs(u.query)
                if u.path == "/v1/user/subscription":
                    if me.no_balance:
                        return self.send(401, {"detail": {"status": "missing_permissions", "message": "The API key you used is missing the permission user_read to execute this operation."}})
                    return self.send(200, {"tier": me.tier, "character_count": me.used, "character_limit": me.limit, "max_credit_limit_extension": me.extra, "next_character_count_reset_unix": 1799712000})
                if u.path == "/v2/voices":
                    a = int(q.get("next_page_token", ["0"])[0])
                    return self.send(200, {"voices": me.voices[a : a + 3], "has_more": a + 3 < len(me.voices), "next_page_token": str(a + 3), "total_count": 0})
                return self.send(404, {"detail": {"code": "not_found", "message": "no such page"}})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self.allowed():
                    return
                u = urlparse(self.path)
                n, me.count = me.count, me.count + 1
                if n in me.refuse:
                    status, detail, headers = me.refuse[n]
                    if status == 0:  # the line goes dead after the request was taken
                        self.connection.close()
                        return
                    return self.send(status, {"detail": detail}, headers)
                vid = u.path.split("/")[3]
                v = next((x for x in me.voices if x["voice_id"] == vid), None)
                if v is None or not u.path.endswith("/with-timestamps"):
                    return self.send(404, {"detail": {"code": "voice_not_found", "message": "A voice with this id was not found."}})
                if body["model_id"] == "eleven_multilingual_v2" and "language_code" in body:
                    return self.send(400, {"detail": {"code": "invalid_parameters", "message": "language_code is not supported by this model", "param": "language_code"}})
                if set(body) - {"text", "model_id", "language_code", "voice_settings", "seed", "previous_text", "next_text"}:
                    return self.send(422, {"detail": [{"loc": ["body"], "msg": "unknown field", "type": "x"}]})
                cost = math.ceil(len(body["text"]) * ((v["sharing"] or {}).get("rate") or 1) * (0.5 if body["model_id"] == "eleven_v4_turbo" else 1))
                if me.used + cost > me.limit and not me.extra:
                    return self.send(402, {"detail": {"type": "payment_required", "code": "insufficient_credits", "message": "Your account does not have enough credits for this operation."}})
                me.used += cost
                me.spoken.append({**body, "voice": vid, "format": parse_qs(u.query)["output_format"][0]})
                sound, when = speech(body["text"])
                return self.send(200, {"audio_base64": base64.b64encode(sound).decode(), "alignment": when, "normalized_alignment": None}, {"character-cost": str(cost), "request-id": f"req{n}"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    @property
    def paid(self) -> int:
        return sum(1 for q in self.asked if q.startswith("POST"))

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def keychain(folder: Path) -> Path:
    """A program that behaves like /usr/bin/security for what Framewright needs, and writes down how it was called."""
    f = folder / "security"
    f.write_text(f"""#!{sys.executable} -I
import json, pathlib, shlex, sys
here = pathlib.Path({str(folder)!r})
box = here / "items.json"
items = json.loads(box.read_text()) if box.exists() else {{}}
with (here / "calls.log").open("a") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
if args == ["-i"]:
    args = shlex.split(sys.stdin.read())
opt = {{args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i] in ("-s", "-a", "-w", "-l")}}
name = f"{{opt.get('-s')}}/{{opt.get('-a')}}"
if (here / "locked").exists():
    sys.exit(36)
if args[0] == "add-generic-password":
    items[name] = opt["-w"]
elif name not in items:
    sys.exit(44)
elif args[0] == "find-generic-password":
    print(items[name])
elif args[0] == "delete-generic-password":
    del items[name]
box.write_text(json.dumps(items))
""")
    f.chmod(0o755)
    return f
