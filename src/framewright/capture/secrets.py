"""Passwords and other private values: named by the agent, read from the environment, never written down."""

from __future__ import annotations

import os
from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import fields, is_dataclass, replace
from typing import Any

from ..core.errors import UserError

# The engine may have been started from another shell, for another project, than the one that calls it now. So when a call needs a variable,
# its name is put on ASKED; the client then repeats the call with the values its own shell has, and they arrive in GIVEN for that call only.
GIVEN: ContextVar[dict[str, str] | None] = ContextVar("given_secrets", default=None)
ASKED: ContextVar[set[str] | None] = ContextVar("asked_secrets", default=None)
HIDDEN = "[hidden]"


def read(names: Iterable[str]) -> dict[str, str]:
    """The values of environment variables; all missing ones are named at once."""
    given, asked = GIVEN.get() or {}, ASKED.get()
    # asked for through a client: the engine's own variables may belong to another project that started it
    own = os.environ if asked is None else {}
    got = {n: given.get(n) or own.get(n) or "" for n in names}
    missing = sorted(n for n, v in got.items() if not v)
    if missing:
        if asked is not None:
            asked.update(missing)
        raise UserError(f"Environment variables not set: {', '.join(missing)}", "Set them in the shell that calls Framewright, for example: set -a; source .env; set +a; framewright call record ... In an MCP session they must be set before Claude Code starts. Give only the names in the steps, never the values")
    return got


# what a page shows in capitals or with other spaces, and what reading a picture confuses
LOOKS = str.maketrans({"o": "0", "i": "1", "l": "1", "|": "1", "s": "5", "b": "8", "z": "2", "\u2013": "-", "\u2014": "-"})


def _flat(s: str) -> tuple[str, list[int]]:
    """The text without spaces and look-alikes, and where each letter of it stood."""
    out, at = [], []
    for i, ch in enumerate(s):
        for c in "" if ch.isspace() else ch.casefold().translate(LOOKS):
            out.append(c)
            at.append(i)
    return "".join(out), at


def _text(s: str, values: list[str]) -> str:
    for v in sorted(values, key=len, reverse=True):
        if len(v) > 2:
            s = s.replace(v, HIDDEN)
        want = _flat(v)[0]
        if len(want) < 4:
            continue
        flat, at = _flat(s)
        k = flat.rfind(want)
        while k >= 0:  # from the end, so the places before stay right
            s = s[: at[k]] + HIDDEN + s[at[k + len(want) - 1] + 1 :]
            k = flat.rfind(want, 0, k)
    return s


def found(texts: Iterable[str], hidden: dict[str, str]) -> list[str]:
    """The names of the values that can be read in some texts."""
    flat = lambda s: "".join(s.casefold().translate(LOOKS).split())
    all_ = [flat(t) for t in texts]
    return [n for n, v in hidden.items() if len(v) > 2 and any(flat(v) in t for t in all_)]


def scrub(x: Any, values: list[str]) -> Any:
    """The same data without the private values, wherever a text is in it: lists, dicts and data classes with all their fields."""
    if not values:
        return x
    if isinstance(x, str):
        return _text(x, values)
    if isinstance(x, dict):
        return {scrub(k, values): scrub(v, values) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return type(x)(scrub(v, values) for v in x)
    if is_dataclass(x) and not isinstance(x, type):
        return replace(x, **{f.name: scrub(getattr(x, f.name), values) for f in fields(x) if f.init})
    return x
