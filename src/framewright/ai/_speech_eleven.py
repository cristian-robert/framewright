"""ElevenLabs: the voices of an account, what a text costs, and buying it once. Every paid sound is kept, so nothing is paid for twice.

API as documented on 24 December 2026: https://elevenlabs.io/docs/api-reference/text-to-speech/convert-with-timestamps"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..capture.secrets import scrub
from ..core import keys
from ..core.errors import UserError
from ..core.paths import cache_dir, sub
from ._speech_text import plain

Tell = Callable[[str], None]  # says what is going on, and raises when the caller cancelled
SERVICE = "elevenlabs"
HOSTS = re.compile(r"https://api(\.us|\.(eu|in|sg)\.residency)?\.elevenlabs\.io|http://127\.0\.0\.1:\d+")
FREE = 1000  # characters one call may cost without a confirmation
WAITS = (2.0, 6.0, 15.0)  # seconds before a request that was turned away for haste is sent again; a refused request costs nothing
DAY = 86400
DEFAULTS_LEAVE = "2026-12-31"  # "All our Default voices will expire on December 31, 2026"


@dataclass(frozen=True)
class Model:
    rate: float = 1.0  # characters charged per character
    longest: int = 5000
    tags: bool = False  # follows [whispers], and reads /IPA/ between slashes
    context: bool = True  # may be told what comes before and after
    language: bool = True  # accepts a language


MODELS = {
    "eleven_v4": Model(longest=100_000, tags=True),
    "eleven_v4_turbo": Model(0.5, 100_000, tags=True),
    "eleven_v3": Model(tags=True, context=False),
    "eleven_multilingual_v2": Model(longest=10_000, language=False),
}


class Refused(UserError):
    """ElevenLabs said no. ``code`` is its own word for why."""

    def __init__(self, message: str, hint: str | None = None, code: str = ""):
        super().__init__(message, hint)
        self.code = code


class NoConnection(UserError):
    pass


@dataclass(frozen=True)
class Balance:
    used: int
    limit: int
    plan: str
    resets: str  # day on which the characters are filled up again
    extra: bool  # the plan goes on past the limit and bills it

    @property
    def left(self) -> int:
        return max(0, self.limit - self.used)


def _base() -> str:
    url = os.environ.get("ELEVENLABS_BASE_URL", "https://api.elevenlabs.io").rstrip("/")
    if not HOSTS.fullmatch(url):  # the key goes to this address
        raise UserError("ELEVENLABS_BASE_URL is not an address of ElevenLabs", "Leave it out, or use one of their regional addresses such as https://api.eu.residency.elevenlabs.io")
    return url


def _folder() -> Path:
    return sub("voice-over", SERVICE)  # beside the projects, not in the cache: it was paid for


def _json(f: Path) -> Any:
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def _write(f: Path, data: bytes) -> None:
    tmp = f.with_name(f".{f.name}.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(f)


class Account:
    """One key and what it opens."""

    def __init__(self, key: keys.Key):
        self._key = key
        self.name = key.account

    # ---- talking to the service

    def _ask(self, method: str, path: str, tell: Tell, params: Any = None, body: Any = None) -> Any:
        """The answer of one request. Only a request that was turned away before any work is sent again: it cost nothing."""
        import httpx

        base = _base()
        paid = method == "POST"
        for wait in (*WAITS, None):
            try:
                with httpx.Client(timeout=httpx.Timeout(20, read=240 if paid else 30), follow_redirects=False) as c:
                    r = c.request(method, base + path, params=params, json=body, headers={"xi-api-key": self._key.value})
            except (httpx.ConnectError, httpx.ConnectTimeout):
                raise NoConnection("No connection to ElevenLabs", "Check the internet connection. Nothing was charged") from None
            except httpx.HTTPError as e:
                if paid:
                    raise NoConnection(f"The connection broke while ElevenLabs was speaking ({type(e).__name__})", "This part may have been charged: look at History in the ElevenLabs app before you repeat the call") from None
                raise NoConnection(f"ElevenLabs did not answer ({type(e).__name__})", "Try again in a moment. Nothing was charged") from None
            if r.is_success:
                return r
            code, said, request = _why(r)
            if r.status_code == 429 and code != "daily_generation_limit_reached" and wait is not None:
                asked = r.headers.get("retry-after", "")
                self._rest(min(60.0, float(asked)) if asked.replace(".", "", 1).isdigit() else wait, tell)
                continue
            raise self._refusal(r.status_code, code, scrub(said, [self._key.value]), request, paid)
        raise AssertionError("unreachable")

    @staticmethod
    def _rest(seconds: float, tell: Tell) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            tell(f"ElevenLabs is busy, trying again in {math.ceil(left)} s")
            time.sleep(min(0.5, left))

    def _refusal(self, status: int, code: str, said: str, request: str, paid: bool) -> Refused:
        who, page = f"the ElevenLabs account {self.name!r}", keys.SERVICES[SERVICE].page
        others = [a for a in keys.accounts(SERVICE)[0] if a != self.name]
        other = f", or use another account: account={others[0]!r}" if others else ""
        again = f"{keys.command()} key add {SERVICE}" + (f" --account {self.name}" if self.name != keys.FROM_SHELL else "")
        no = lambda m, h: Refused(m, h, code)
        if code in ("missing_permissions", "insufficient_permissions"):
            return no(f"The key of {who} may not do this: {said}", f"Give it the permissions Text to Speech, Voices (read) and User (read) at {page}")
        if code in ("insufficient_credits", "quota_exceeded"):
            return no(f"There are not enough characters left in {who}", f"{said}. Wait until they are filled up again, or add credits in the ElevenLabs app{other}")
        if code in ("paid_plan_required", "subscription_required", "feature_not_available", "voice_access_denied"):
            return no(f"The plan of {who} does not include this voice: {said}", f"Choose another with catalog(kind='voices'). Voices from the public library need a paid plan{other}")
        if code == "model_access_denied":
            return no(f"The plan of {who} does not include this model: {said}", "Take another model")
        if code == "voice_not_found" or (status == 404 and "/text-to-speech/" in request):
            return no(f"ElevenLabs does not know this voice in {who}", "catalog(kind='voices') lists the voices of the account")
        if status == 401:
            return no(f"ElevenLabs does not accept the key of {who}", f"Make a new key at {page}, then run in a terminal: {again}")
        if status == 402:
            return no(f"ElevenLabs asks for a payment in {who}: {said}", f"Look at the subscription in the ElevenLabs app{other}")
        if status == 429:
            return no(f"ElevenLabs is turning requests away: {said}", "Wait a minute and repeat the call. Nothing was charged for this part")
        if status >= 500:
            return no(f"ElevenLabs has a problem on its side ({status})", "Try again later." + (" Look at History in the ElevenLabs app first: it is not certain that this part was not charged" if paid else ""))
        return no(f"ElevenLabs refused: {said} ({code or status})", None)

    # ---- the account

    def balance(self, tell: Tell = lambda m: None) -> Balance:
        d = self._ask("GET", "/v1/user/subscription", tell).json()
        at = d.get("next_character_count_reset_unix")
        extra = d.get("max_credit_limit_extension", 0)
        return Balance(int(d.get("character_count", 0)), int(d.get("character_limit", 0)), str(d.get("tier", "")), datetime.fromtimestamp(at, UTC).date().isoformat() if at else "", extra not in (0, None))

    def _voices_file(self) -> Path:
        return cache_dir(SERVICE) / f"voices-{self.name}.json"

    def voices(self, older_than: float | None = None) -> list[dict[str, Any]]:
        """The voices of the account, from the list fetched before while it is fresh."""
        f = self._voices_file()
        had = _json(f)
        fresh = (600 if self.name == keys.FROM_SHELL else DAY) if older_than is None else older_than
        if had and time.time() - had["at"] < fresh:
            return had["voices"]
        out: list[dict[str, Any]] = []
        page: dict[str, Any] = {"page_size": 100, "include_total_count": "false"}
        try:
            while True:
                d = self._ask("GET", "/v2/voices", lambda m: None, params=page).json()
                out += [_voice(v) for v in d.get("voices", [])]
                if not d.get("has_more") or not d.get("next_page_token") or len(out) > 2000:
                    break
                page["next_page_token"] = d["next_page_token"]
        except NoConnection:
            if had:
                return had["voices"]
            raise
        _write(f, json.dumps({"at": time.time(), "voices": out}, ensure_ascii=False).encode())
        return out

    def forget(self) -> None:
        self._voices_file().unlink(missing_ok=True)

    def find(self, wanted: str) -> dict[str, Any]:
        """A voice by its id or name."""
        key = plain(wanted)
        for age in (None, 30.0):  # a voice added a moment ago is not in the stored list
            vs = self.voices(age)
            if hit := next((v for v in vs if v["id"] == wanted.strip()), None):
                return hit
            hits = [v for v in vs if plain(v["name"]) == key] or [v for v in vs if plain(re.split(r"\s[-–—|(]", v["name"])[0]) == key]
            if len(hits) == 1:
                return hits[0]
            if hits:
                raise UserError(f"{len(hits)} voices are called {wanted!r}", "Give the id: " + "; ".join(f"{v['id']} ({v['name']}, {v['desc']})" for v in hits[:6]))
        if re.fullmatch(r"[A-Za-z0-9]{20}", wanted.strip()):
            return {"id": wanted.strip(), "name": wanted.strip(), "gender": "", "language": "", "languages": [], "desc": "", "category": "library", "rate": 1.0}
        near = [v for v in vs if key[:4] and key[:4] in plain(v["name"])] or vs
        raise UserError(f"No voice {wanted!r} in the ElevenLabs account {self.name!r}", "There are: " + "; ".join(line(v) for v in near[:8]) + ". catalog(kind='voices') lists all")

    def choose(self, wanted: str | dict[str, Any] | None, lang: str) -> dict[str, Any]:
        """The voice for a language: named in the call, or the default the project keeps for it."""
        if isinstance(wanted, dict):
            two = lang.split("-")[0].lower()
            wanted = next((str(v) for k in (lang.lower(), two) for q, v in wanted.items() if v and str(q).lower().replace("_", "-") == k), None)
        if wanted:
            return self.find(wanted)
        some = ranked(self.voices(), lang)
        two = lang.split("-")[0].lower()
        raise UserError(
            f"No voice is chosen for {two}",
            f'Name one (voice="..."), or keep it for the whole project: project_history(action="brand", value={{"voices": {{"{two}": "<name or id>"}}}}). In this account: ' + ("; ".join(line(v) for v in some[:8]) or "no voice yet; add one from the Voice Library in the ElevenLabs app"),
        )

    # ---- buying

    def speak(self, o: Order, tell: Tell) -> Path:
        """Have one text spoken, and keep the sound and the times. Called only for what is not there yet."""
        body: dict[str, Any] = {"text": o.told, "model_id": o.model, "seed": o.take}
        m = MODELS[o.model]
        if m.language:
            body["language_code"] = o.lang
        if o.settings:
            body["voice_settings"] = o.settings
        if m.context and o.before:
            body["previous_text"] = o.before[-300:]
        if m.context and o.after:
            body["next_text"] = o.after[:300]
        r = self._ask("POST", f"/v1/text-to-speech/{o.voice['id']}/with-timestamps", tell, {"output_format": o.sound}, body)
        d = r.json()
        if not d.get("audio_base64"):
            raise Refused("ElevenLabs answered without any sound", "Look at History in the ElevenLabs app before you repeat the call", "no_audio")
        f = o.file
        _write(f, base64.b64decode(d["audio_base64"]))
        asked, charged = o.cost, r.headers.get("character-cost", "")
        cost = int(charged) if charged.isdigit() else asked
        note = {
            "told": o.told, "voice": o.voice["id"], "voice_name": o.voice["name"], "model": o.model, "lang": o.lang, "settings": o.settings, "take": o.take, "alignment": d.get("alignment") or d.get("normalized_alignment"),
            "cost": cost, "request": r.headers.get("request-id", ""), "account": self.name, "made": datetime.now(UTC).isoformat(timespec="seconds"),
        }  # fmt: skip
        _write(f.with_suffix(".json"), json.dumps(note, ensure_ascii=False).encode())
        if abs(cost - asked) > max(1, 0.02 * asked):  # some voices cost more: the next price is told right
            rates = _json(_rates()) or {}
            rates[f"{o.voice['id']} {o.model}"] = cost / max(1, len(o.told))
            _write(_rates(), json.dumps(rates).encode())
        return f


def _rates() -> Path:
    return cache_dir(SERVICE) / "rates.json"


def _why(r: Any) -> tuple[str, str, str]:
    """(code, message, address) of a refusal, in the present and the older form of their errors."""
    try:
        d = r.json().get("detail")
    except (ValueError, AttributeError):
        d = None
    path = str(r.request.url.path)
    if isinstance(d, dict):
        return str(d.get("code") or d.get("status") or ""), str(d.get("message") or d.get("code") or "").strip().rstrip("."), path
    if isinstance(d, list) and d and isinstance(d[0], dict):
        return "invalid_parameters", f"{'.'.join(map(str, d[0].get('loc', [])))}: {d[0].get('msg', '')}", path
    return "", str(d or r.reason_phrase or "no reason given"), path


def _voice(v: dict[str, Any]) -> dict[str, Any]:
    tag = {k: str(x) for k, x in (v.get("labels") or {}).items() if x}
    langs = [tag["language"]] if tag.get("language") else []
    langs += [str(q["language"]) for q in v.get("verified_languages") or [] if q.get("language") and q["language"] not in langs]
    rate = (v.get("sharing") or {}).get("rate")
    look = [tag.get("accent"), tag.get("age"), tag.get("descriptive") or tag.get("description"), tag.get("use_case"), " ".join(str(v.get("description") or "").split())[:140]]
    out = {
        "id": str(v["voice_id"]), "name": str(v.get("name") or v["voice_id"]), "gender": tag.get("gender", ""), "language": tag.get("language", ""), "languages": langs,
        "desc": ", ".join(str(x).replace("_", " ") for x in look if x), "category": str(v.get("category") or ""), "rate": float(rate) if isinstance(rate, (int, float)) and rate > 0 else 1.0,
    }  # fmt: skip
    if out["category"] == "premade":
        out["leaves"] = DEFAULTS_LEAVE
    return out


def speaks(v: dict[str, Any], lang: str) -> bool:
    """Whether a voice was recorded in this language. The others speak it too, but are not at home in it."""
    return lang.split("-")[0].lower() in {str(q).split("-")[0].lower() for q in v["languages"][:1] or [v["language"]]}


def ranked(vs: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
    """Voices at home in the language first; those that ElevenLabs takes away last."""
    two = lang.split("-")[0].lower()
    return sorted(vs, key=lambda v: ("leaves" in v, not speaks(v, lang), two not in {str(q).split("-")[0].lower() for q in v["languages"]}, v["rate"] > 1))


def line(v: dict[str, Any]) -> str:
    return f"{v['name']} [{v['id']}]" + (f" ({', '.join(x for x in (v['gender'], v['language']) if x)})" if v["gender"] or v["language"] else "")


def account(name: str | None = None) -> Account:
    return Account(keys.get(SERVICE, name))


def welcome(name: str, value: str) -> str:
    """Store a key and say what it opens. Asking for the balance costs nothing."""
    a = Account(keys.Key(SERVICE, name, keys.usable(value)))
    try:
        b = a.balance()
        what = f"Plan {b.plan}: {b.left:,} of {b.limit:,} characters left" + (f", filled up again on {b.resets}" if b.resets else "") + "."
    except NoConnection:
        what = "ElevenLabs could not be reached, so the key is not tested yet."
    except Refused as e:
        if e.code not in ("missing_permissions", "insufficient_permissions"):
            raise
        what = f"It may not read the balance, so replies cannot say what is left. {e.hint}."
    default = keys.add(SERVICE, name, value)
    a.forget()
    return f"Stored in the Keychain as {name!r}{' (default)' if default else ''}. {what}"


# ---- one text to be spoken, its price, and all of a call


@dataclass
class Order:
    told: str  # exactly what is sent
    voice: dict[str, Any]
    lang: str
    model: str = "eleven_v4"
    settings: dict[str, float] | None = None  # None = as the owner set them in the app
    take: int = 1  # another number is another performance, and is paid for again
    before: str = field(default="", compare=False)  # the neighbours help the melody; they are not part of what is bought
    after: str = field(default="", compare=False)
    sound: str = field(default="mp3_44100_128", compare=False)

    @property
    def file(self) -> Path:
        what = [self.told, self.model, self.lang if MODELS[self.model].language else "", self.settings, self.take]
        return _folder() / f"{self.voice['id']}-{hashlib.sha1(json.dumps(what, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]}.mp3"

    @property
    def paid(self) -> bool:
        return self.file.exists() and self.file.with_suffix(".json").exists()

    @property
    def cost(self) -> int:
        """Characters ElevenLabs will charge."""
        rate = (_json(_rates()) or {}).get(f"{self.voice['id']} {self.model}") or MODELS[self.model].rate * float(self.voice.get("rate", 1.0))
        return math.ceil(len(self.told) * rate - 1e-6)

    @property
    def note(self) -> dict[str, Any]:
        return json.loads(self.file.with_suffix(".json").read_text())


@dataclass
class Bill:
    need: int  # characters to pay for now
    had: int  # characters paid for before
    letters: int  # characters of the texts to pay for; a cheaper model charges less for them
    account: str
    balance: Balance | None
    used: int = 0  # charged by this call
    why: str = ""  # why the balance is not known

    @property
    def big(self) -> bool:
        return max(self.need, self.letters) > FREE

    def reply(self) -> dict[str, Any]:
        d: dict[str, Any] = {"used": self.used, "account": self.account}
        if self.had:
            d["paid_before"] = self.had
        if self.balance:
            d |= {"left": self.balance.left - self.used, "plan": self.balance.plan, **({"filled_up_on": self.balance.resets} if self.balance.resets else {})}
            if self.balance.plan == "free":
                d["note"] = "Voices made on the free plan may not be used commercially, not even after an upgrade."
        else:
            d["left"] = None
            d["note"] = self.why
        return d


def bill(a: Account, orders: list[Order]) -> Bill:
    """What a call costs now. Free of charge itself."""
    todo = {o.file: o for o in orders if not o.paid}
    need, letters = sum(o.cost for o in todo.values()), sum(len(o.told) for o in todo.values())
    had = sum(o.cost for o in orders if o.paid)
    try:
        return Bill(need, had, letters, a.name, a.balance())
    except UserError as e:
        if need and not (isinstance(e, Refused) and e.code in ("missing_permissions", "insufficient_permissions")):
            raise
        return Bill(need, had, letters, a.name, None, why=e.message)


def number(spend: Any) -> int | None:
    if spend in (None, ""):
        return None
    if isinstance(spend, bool) or not re.fullmatch(r"[\d.,_ ]+", str(spend)) or not (d := re.sub(r"\D", "", str(spend))):
        raise UserError(f"spend must be the number of characters you were told, not {spend!r}")
    return int(d)


def agree(b: Bill, spend: int | None) -> None:
    """Stops a call that would cost more than the caller has agreed to. The number must be the one that was told."""
    if not b.need or spend == b.need:
        return
    left = b.balance.left if b.balance else None
    short = left is not None and b.need > left
    if not b.big and not short and (spend is None or spend >= b.need):
        return
    what = f"This costs {b.need:,} characters of the ElevenLabs account {b.account!r}" + (f", which has {left:,} left" if left is not None else "")
    if short:
        what += ". The rest is billed on top of the plan" if b.balance and b.balance.extra else ". That is not enough unless credits were bought on top"
    raise UserError(f"{what}. Nothing was generated", f"To go ahead, repeat the same call with spend={b.need}")


_one = threading.Lock()  # one paid request at a time: plans allow few, and two equal calls must not both pay


def buy(a: Account, b: Bill, orders: list[Order], progress: Callable[[float, str], None]) -> None:
    """Have everything spoken that is not there yet, in order. What is finished stays, whatever happens after it."""
    todo = [o for o in orders if not o.paid]
    best = "mp3_44100_192" if b.balance and b.balance.plan not in ("", "free", "starter", "go", "trial") else "mp3_44100_128"
    done = 0
    for n, o in enumerate(todo):
        tell = lambda m, n=n: progress(n / len(todo), m)
        tell(f"ElevenLabs speaks part {n + 1} of {len(todo)}")
        o.sound = best
        with _one:
            if o.paid:
                continue
            try:
                a.speak(o, tell)
            except UserError as e:
                if len(todo) == 1:
                    raise
                left = {q.file: q for q in todo if not q.paid}.values()
                rest = sum(q.cost for q in left)
                kept = f"{done} of {len(todo)} parts were made before this and are kept: the same call goes on from there and costs {rest:,} characters" + (f" (spend={rest})" if max(rest, sum(len(q.told) for q in left)) > FREE else "")
                raise UserError(f"Part {n + 1} of {len(todo)}: {e.message}", f"{e.hint}. {kept}" if e.hint else kept) from None
        b.used += int(o.note["cost"])
        done += 1
        rest = sum(q.cost for q in {q.file: q for q in todo if not q.paid}.values())  # the first part shows what the voice really costs
        if rest and b.used + rest > max(b.need, FREE) + len(todo):
            raise UserError(
                f"This voice costs more than it said: {b.used:,} characters were charged for {done} of {len(todo)} parts, and the rest would cost {rest:,} more, over the {b.need:,} that were agreed. It stopped there",
                f"What was made is kept. To go on, repeat the same call with spend={rest}, or choose another voice",
            )


def pace(voice: str) -> float:
    """Characters a voice says in a second, from what it has said before."""
    said = [(len(d["told"]), d["alignment"]["character_end_times_seconds"][-1]) for f in sorted(_folder().glob(f"{voice}-*.json"))[-40:] if (d := _json(f)) and (d.get("alignment") or {}).get("character_end_times_seconds")]
    letters, seconds = sum(a for a, _ in said), sum(b for _, b in said)
    return float(np.clip(letters / seconds, 8, 25)) if seconds > 3 else 15.0
