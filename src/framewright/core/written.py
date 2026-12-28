"""Which files are ours. A name the caller did not give is only used when nothing is there, or something we wrote and nobody touched since."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

from .errors import UserError
from .model import Project
from .paths import cache_dir


def _ledger() -> Path:
    return cache_dir("photo") / "written.json"


def _read() -> dict[str, int]:
    try:
        return json.loads(_ledger().read_text())
    except (OSError, ValueError):
        return {}


def ours(f: Path) -> bool:
    """Was this file written by an earlier call and left untouched since?"""
    try:
        return _read().get(str(f)) == f.stat().st_mtime_ns
    except OSError:
        return False


def remember(f: Path) -> None:
    d = _read()
    d.pop(str(f), None)  # the newest entries stand last and are kept longest
    d[str(f)] = f.stat().st_mtime_ns
    _ledger().write_text(json.dumps(dict(list(d.items())[-2000:])))


def key(f: Path) -> str:
    """The same for names that this Mac's disk takes for one: capitals make no difference there."""
    return str(f).casefold()


def moved(wanted: Path, got: Path) -> str:
    """What to say when another name was taken; nothing when it is the wanted one."""
    return "" if got == wanted else f"{wanted.name} was already there and is not from this tool, so the file is {got.name}"


def free(f: Path, taken: Collection[str] = ()) -> Path:
    """This name, or the next one with a number that belongs to nobody else. taken: key() of names used by this call."""
    q, n = f, 2
    while key(q) in taken or (q.exists() and not ours(q)):
        q, n = f.with_name(f"{f.stem}-{n}{f.suffix}"), n + 1
    return q


def keep_sources(doc: Project, dest: Path) -> None:
    """A film is never written over the footage it is made from, whatever name was given: that would be the end of the original."""
    if not dest.is_file():
        return
    for a in doc.assets.values():
        q = Path(a.path)
        if q.is_file() and q.samefile(dest):
            raise UserError(f"{dest} is used in this project as {a.id} ({a.name}); writing over it would destroy the original", f"Give another name, for example {dest.stem}-edit{dest.suffix}")
