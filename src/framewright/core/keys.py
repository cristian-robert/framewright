"""Keys of online services. They live in the macOS Keychain under a name; files, logs and replies only ever hold the name."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .errors import UserError
from .paths import home

SECURITY = "/usr/bin/security"
FROM_SHELL = "environment"  # the name of a key that came from an environment variable


@dataclass(frozen=True)
class Service:
    title: str
    variable: str
    page: str  # where its owner makes a key


SERVICES = {"elevenlabs": Service("ElevenLabs", "ELEVENLABS_API_KEY", "https://elevenlabs.io/app/developers/api-keys")}


@dataclass(frozen=True)
class Key:
    service: str
    account: str
    value: str = field(repr=False)


def service(name: str) -> Service:
    if name.lower() not in SERVICES:
        raise UserError(f"No keys are kept for {name!r}", f"Services: {', '.join(SERVICES)}")
    return SERVICES[name.lower()]


def _file() -> Path:
    return home() / "keys.json"


def accounts(name: str) -> tuple[list[str], str | None]:
    """The names of the stored keys, and the one used when nothing else is asked for."""
    try:
        d = json.loads(_file().read_text()).get(name, {})
    except (OSError, ValueError):
        return [], None
    return list(d.get("accounts", [])), d.get("default")


def _note(name: str, known: list[str], default: str | None) -> None:
    f = _file()
    d = json.loads(f.read_text()) if f.exists() else {}
    d[name] = {"accounts": known, "default": default}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(f)


def _security(args: list[str], say: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([SECURITY, *args], input=say, capture_output=True, text=True, check=False)


def _read(name: str, account: str) -> str:
    r = _security(["find-generic-password", "-s", f"framewright.{name}", "-a", account, "-w"])
    if r.returncode == 0:
        return r.stdout.strip()
    if r.returncode == 44:  # not there
        return ""
    raise UserError("The Keychain could not be read", "Unlock it (Keychain Access, or log in on the screen of this Mac) and try again")


def usable(value: str) -> str:
    """The key without what surrounds it in files. Says what is wrong without repeating it."""
    v = value.strip().strip("\"'")
    if not v:
        raise UserError("No key was given", "Paste it when asked, or pipe it in")
    if not re.fullmatch(r"[A-Za-z0-9._~+/=-]{8,512}", v):
        raise UserError("That does not look like a key: it has spaces or characters a key never has", "Copy it again, without anything around it")
    return v


def add(name: str, account: str, value: str) -> bool:
    """Store a key; the first one becomes the default. True when it is the default."""
    service(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,39}", account) or account == FROM_SHELL:
        raise UserError(f"An account cannot be called {account!r}", "Letters, digits, dot, dash and @, at most 40")
    v = usable(value)
    # through standard input: what stands on a command line can be read by every program on the Mac
    r = _security(["-i"], f'add-generic-password -U -s "framewright.{name}" -a "{account}" -l "Framewright: {service(name).title} ({account})" -w "{v}"\n')
    if r.returncode != 0 or _read(name, account) != v:
        raise UserError("The Keychain did not take the key", "Unlock it (Keychain Access, or log in on the screen of this Mac) and try again")
    known, default = accounts(name)
    default = default or account
    _note(name, [*[k for k in known if k != account], account], default)
    return default == account


def use(name: str, account: str) -> None:
    known, _ = accounts(name)
    _known(name, account)
    _note(name, known, account)


def remove(name: str, account: str) -> str | None:
    """Forget a key; returns the default that is left."""
    known, default = accounts(name)
    _known(name, account)
    r = _security(["delete-generic-password", "-s", f"framewright.{name}", "-a", account])
    if r.returncode not in (0, 44):
        raise UserError("The Keychain did not let go of the key", "Unlock it and try again")
    left = [k for k in known if k != account]
    default = default if default != account else (left[0] if left else None)
    _note(name, left, default)
    return default


def _known(name: str, account: str) -> None:
    known, _ = accounts(name)
    if account not in known:
        raise UserError(f"No {service(name).title} account called {account!r}", f"Stored: {', '.join(known)}" if known else how(name))


def command() -> str:
    """How to call Framewright in any terminal, also where it is not on the PATH."""
    f = Path(sys.executable).with_name("framewright")
    return shlex.quote(str(f)) if f.exists() else "framewright"


def how(name: str) -> str:
    return f"The owner of the account runs `{command()} key add {name}` in a terminal and pastes a key from {service(name).page}"


def get(name: str, account: str | None = None) -> Key:
    """The key to use: the account asked for, else the default one, else the environment variable of the service. A stored key comes
    before the variable, so that it does not depend on the shell who pays."""
    s = service(name)
    if account and account != FROM_SHELL:
        _known(name, account)
    who = account or accounts(name)[1]
    if who and who != FROM_SHELL:
        if v := _read(name, who):
            return Key(name, who, v)
        raise UserError(f"The key of the {s.title} account {who!r} is not in the Keychain any more", f"Add it again: {command()} key add {name} --account {who}")
    from ..capture import secrets

    try:
        return Key(name, FROM_SHELL, usable(secrets.read([s.variable])[s.variable]))
    except UserError as e:
        if "not set" not in e.message:
            raise UserError(f"{s.variable}: {e.message[0].lower()}{e.message[1:]}", e.hint) from None
        raise UserError(f"Framewright has no {s.title} key yet", how(name)) from None


def from_file(path: str, variable: str) -> str:
    """One variable of a .env file. Nothing else in the file is looked at or shown."""
    f = Path(path).expanduser()
    if not f.is_file():
        raise UserError(f"No file {path}")
    for line in f.read_text(errors="replace").splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if m and m[1] == variable:
            v = m[2].strip()
            if v[:1] in "\"'" and v[:1] and v.find(v[0], 1) > 0:
                return v[1 : v.find(v[0], 1)]
            return re.split(r"\s+#", v, maxsplit=1)[0]
    raise UserError(f"{path} has no variable {variable}", "Name it with --var")


def shown(name: str) -> str:
    """One line for people: which accounts there are."""
    known, default = accounts(name)
    if known:
        return ", ".join(f"{k} (default)" if k == default else k for k in known)
    return f"from {service(name).variable}" if os.environ.get(service(name).variable) else "none"
