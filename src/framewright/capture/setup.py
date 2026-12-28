"""The state a page starts in: stored values, the date, random numbers, prepared answers from the network. So a real app shows the same
picture every time, with made-up data and without touching its server."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, ValidationError

from ..core.errors import UserError
from ..core.model import explain
from .gate import Gate, Rule, Rules, kind_of, recorded

HOW = (
    'setup={"local_storage":{"key":value | "@file.json" | {"secret":"NAME"}}, "session_storage":{...}, "cookies":{"name":"value"}, "script":"js or path.js", "time":"2027-01-12T17:40:00+02:00", "random":7, '
    '"answers":[{"url":"https://api.example.com/v1/plan","json":{...}}, {"url":"...","method":"GET","real":true}] or a .json/.har file, "block":["*"], "each_frame":"js"}'
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str  # address with * for anything, or a host name
    method: str | None = None
    body: Any = None  # answers only a request whose JSON contains this
    status: int = 200
    reply: Any = None
    text: str | None = None
    file: str | None = None
    folder: str | None = None  # a built site: paths are files in it, everything else is its index.html
    headers: dict[str, str] = {}
    real: bool = False  # no answer: requests that fit this one go to the real server


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_storage: dict[str, Any] = {}
    session_storage: dict[str, Any] = {}
    cookies: dict[str, Any] = {}
    script: str | None = None  # runs before the page's own scripts, on every page
    time: str | None = None
    frozen: bool | None = None  # the clock stands still; unset: in stills yes, in films no
    random: int | None = None
    answers: list[Answer] = []
    har: str | None = None
    block: list[str] = []
    each_frame: str | None = None  # exact films: runs before every picture, with t (seconds) and frame (number)

    @property
    def network(self) -> bool:
        return bool(self.answers or self.block or self.har)


def load(raw: Any) -> tuple[Any, str | None]:
    """What was written, and the folder its own paths start from."""
    if isinstance(raw, str) and raw:
        return _json(raw), str(Path(raw).expanduser().resolve().parent)
    return raw or {}, None


def parse(raw: Any, base: str | None = None) -> Setup:
    """From a dict or the path of a .json file. Files it names are read when the page asks for them, but must exist now."""
    if isinstance(raw, str):
        raw, base = load(raw)
    if not raw:
        return Setup()
    if not isinstance(raw, dict):
        raise UserError(f"setup is not an object: {raw!r}"[:200], HOW)
    d = dict(raw)
    for a, b in (("localStorage", "local_storage"), ("sessionStorage", "session_storage"), ("seed", "random"), ("date", "time"), ("clock", "time")):
        if a in d:
            d.setdefault(b, d.pop(a))
    if isinstance(d.get("block"), str):
        d["block"] = [d["block"]]
    if isinstance(d.get("answers"), str):
        f = _path(d.pop("answers"), base)
        if f.suffix == ".har":
            d["har"] = str(f)
        else:
            base, got = str(f.parent), _json(str(f))
            d["answers"] = got["answers"] if isinstance(got, dict) and "answers" in got else got
    if isinstance(d.get("answers"), list):
        d["answers"] = [{("reply" if k == "json" else k): v for k, v in q.items()} if isinstance(q, dict) else q for q in d["answers"]]
    try:
        s = Setup.model_validate(d)
    except ValidationError as e:
        raise UserError(f"setup: {explain(e)}", HOW) from None
    for a in s.answers:
        if sum(q is not None for q in (a.reply, a.text, a.file, a.folder)) > 1:
            raise UserError(f"The answer for {a.url} has more than one content", "Give one of json, text, file or folder")
        if a.real and (a.reply is not None or a.text is not None or a.file or a.folder or a.status != 200):
            raise UserError(f"The answer for {a.url} is prepared and real at the same time", "real=true sends these requests to the real server; leave out its content")
        if a.url.startswith("file:"):
            raise UserError(f"{a.url} is a file, and files are read directly", "Only addresses on the network can be answered")
        for k in ("file", "folder"):
            if v := getattr(a, k):
                p = _path(v, base)
                if not (p.is_dir() if k == "folder" else p.is_file()):
                    raise UserError(f"The answer for {a.url}: no {k} {v}")
                setattr(a, k, str(p))
    for store in (s.local_storage, s.session_storage, s.cookies):
        for k, v in store.items():
            if isinstance(v, str) and v.startswith("@"):
                store[k] = f"@{_path(v[1:], base, must=True)}"
    if s.script and "\n" not in s.script and s.script.strip().endswith((".js", ".mjs")):
        s.script = _path(s.script.strip(), base, must=True).read_text()
    moment(s.time)
    return s


def _path(v: str, base: str | None, must: bool = False) -> Path:
    p = Path(v).expanduser()
    p = p if p.is_absolute() or not base else Path(base) / p
    if must and not p.is_file():
        raise UserError(f"setup: no file {v}")
    return p.resolve()


def _json(path: str) -> Any:
    try:
        return json.loads(Path(path).expanduser().read_text())
    except OSError:
        raise UserError(f"No file {path}", HOW) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise UserError(f"{path} is not valid JSON: {e}") from None


def moment(t: str | None) -> float | None:
    """Seconds since 1970; a time without a zone is this Mac's."""
    if not t:
        return None
    try:
        return dt.datetime.fromisoformat(t).timestamp()
    except ValueError:
        raise UserError(f"setup.time {t!r} is not a date", "For example 2027-01-12T17:40:00+02:00") from None


def private(s: Setup) -> set[str]:
    """Names of the environment variables it uses."""
    return {v["secret"] for store in (s.local_storage, s.session_storage, s.cookies) for v in store.values() if isinstance(v, dict) and set(v) == {"secret"}}


def _values(store: dict[str, Any], hidden: dict[str, str]) -> dict[str, str]:
    out = {}
    for k, v in store.items():
        if isinstance(v, dict) and set(v) == {"secret"}:
            out[k] = hidden[v["secret"]]
        elif isinstance(v, str):
            out[k] = Path(v[1:]).read_text() if v.startswith("@") else v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)
    return out


# The real clock stays within reach of the recorder, whatever the page is told.
REAL = "Object.defineProperty(window, '__fwWall', {value: (n => () => n())(Date.now.bind(Date))});"
DATE = """(() => { const R = Date, now = %s;
  const D = new Proxy(R, { construct: (T, a, N) => Reflect.construct(T, a.length ? a : [now()], N), apply: () => new R(now()).toString(), get: (T, k) => k === 'now' ? now : Reflect.get(T, k) });
  R.prototype.constructor = D; window.Date = D;
  const F = Intl.DateTimeFormat.prototype, f = Object.getOwnPropertyDescriptor(F, 'format').get, p = F.formatToParts;
  Object.defineProperty(F, 'format', { configurable: true, get() { const g = f.call(this); return d => g(d === undefined ? now() : d) } });
  F.formatToParts = function (d) { return p.call(this, d === undefined ? now() : d) }; })();"""
RANDOM = """(() => { let a = %d >>> 0; Math.random = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } })();"""
# Only on the site of the first page, and once: afterwards the app itself may change the values.
STORE = """(() => { if (%s !== (location.protocol === 'file:' ? 'file:' : location.origin)) return; try { if (sessionStorage.getItem('__fwSet')) return; sessionStorage.setItem('__fwSet', '1');
  for (const [k, v] of Object.entries(%s)) localStorage.setItem(k, v); for (const [k, v] of Object.entries(%s)) sessionStorage.setItem(k, v); } catch (e) {} })();"""


def origin(url: str) -> str:
    """Where a page keeps its values, exactly as the browser writes it: 127.0.0.1 and localhost are two places here."""
    u = urlsplit(url)
    return "file:" if u.scheme == "file" else f"{u.scheme}://{u.netloc}"


def scripts(s: Setup, home: str, hidden: dict[str, str], still: bool, clock: bool = True) -> list[str]:
    """What runs in every page before its own scripts. clock: false when the caller moves time itself."""
    out = [REAL] if clock else []
    if clock and (at := moment(s.time)) is not None:
        ms = round(at * 1000)
        out.append(DATE % (f"() => {ms}" if (still if s.frozen is None else s.frozen) else f"(n => () => n() + {ms - round(time.time() * 1000)})(R.now.bind(R))"))
    if s.random is not None:
        out.append(RANDOM % s.random)
    if s.local_storage or s.session_storage:
        out.append(STORE % (json.dumps(origin(home)), json.dumps(_values(s.local_storage, hidden)), json.dumps(_values(s.session_storage, hidden))))
    if s.script:
        out.append(s.script)
    return out


def network(s: Setup, home: str) -> Gate | None:
    """The gate for all traffic of the page, when any of it is answered or refused."""
    if not s.network:
        return None
    rules = [
        Rule(a.url, a.method and a.method.upper(), a.body, status=a.status, head=a.headers, folder=Path(a.folder) if a.folder else None, real=a.real, listed=a.url, **_content(a))
        for a in s.answers
    ]  # fmt: skip
    return Gate(Rules([*rules, *(recorded(Path(s.har)) if s.har else [])], s.block, home))


def _content(a: Answer) -> dict[str, Any]:
    if a.file:
        return {"data": Path(a.file).read_bytes(), "kind": kind_of(Path(a.file))}
    if a.reply is not None:
        return {"data": json.dumps(a.reply, ensure_ascii=False).encode(), "kind": "application/json; charset=utf-8"}
    return {"data": (a.text or "").encode()}


async def prepare(box: Any, s: Setup, home: str, hidden: dict[str, str], still: bool, clock: bool = True) -> None:
    """Put a fresh browser context into the state."""
    for js in scripts(s, home, hidden, still, clock):
        await box.add_init_script(js)
    if s.cookies:
        if origin(home) == "file:":
            raise UserError("A page from a file has no cookies", "Serve it, for example with python -m http.server, or use local_storage")
        await box.add_cookies([{"name": k, "value": v, "url": origin(home) + "/"} for k, v in _values(s.cookies, hidden).items()])
