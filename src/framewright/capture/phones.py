"""Stills of an app in a simulator, an emulator or a phone: of the screen as it is now, or wherever a Maestro flow says takeScreenshot."""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from . import android, ios, secrets
from .log import Film, Shot, leave
from .stills import Kept

UNTRIED = "Stills of an app have not been tried on a real simulator yet: look at the pictures, and at the status bar and the theme of the simulator afterwards"


def names(on: str, devices: list[str | None]) -> list[tuple[str, str]]:
    """(id, name) of every device that was asked for."""
    return [ios.pick(d)[:2] if on == "ios" else android.pick(d) for d in devices]


def flow_words(locale: str | None, words: dict[str, Any]) -> dict[str, str]:
    """What a flow knows about the language of this round, as ${MAESTRO_...}."""
    env = {f"MAESTRO_{re.sub(r'[^A-Z0-9]+', '_', k.upper())}": str(v) for k, v in words.items()}
    return {**env, **({"MAESTRO_LOCALE": locale.replace("-", "_"), "MAESTRO_LANG": locale.split("-")[0]} if locale else {})}


def take(on: str, jobs: list[tuple[str, tuple[str, str], str | None, bool | None, dict[str, str]]], flow: Path | None, label: str, app: str | None, settle: float, private: list[str], clean: bool, limit: float, folder: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], keep: Kept) -> None:
    """jobs: (what it is called, device, language, dark, variables for the flow), those of one device in a row. keep(number, a film without
    pictures that move) is called after each."""
    hidden = secrets.read(private)
    device: Any = None
    held: Any = None  # one device stays ready for all its rounds: starting it takes the longest

    def one(who: tuple[str, str], locale: str | None, dark: bool | None, env: dict[str, str]) -> list[Shot]:
        nonlocal device, held
        if who != device:
            if held:
                held.__exit__(None, None, None)
            held = None
            new = ios.ready(who[0], clean, tell) if on == "ios" else android.ready(who[0], clean)
            new.__enter__()
            held, device = new, who
        with ios.ready(who[0], False, tell, dark) if on == "ios" else android.ready(who[0], False, dark, app, locale):
            if flow:
                with tempfile.TemporaryDirectory(prefix="fw-flow-") as d:
                    ios.run_flow(who[0], flow, Path(d), env, hidden, cancelled, limit, lambda: _picture(on, who[0]), folder / "stopped.png")
                    shots = ios.shots_of(Path(d))
                if not shots:
                    raise UserError("The flow took no picture", "Put - takeScreenshot: name at the places you want")
                return shots
            _open(on, who[0], app, locale)
            if app or dark is not None:
                time.sleep(settle)
            png = _picture(on, who[0])
            got = ios.shot(label, png, [], ios.pixels_per_point(who[0]) if on == "ios" else 0.0)
            got.boxes = (android.boxes(who[0], got.size) if on == "android" else None) or ios.words(png)
            return [got]

    def film(name: str, *a: Any) -> Film:
        out = Film({}, 0.0, (0, 0), notes=[android.UNTRIED if on == "android" else UNTRIED])
        try:
            out.shots = one(*a)
        except UserError as e:
            out.failed = " ".join(q for q in (f"{name}: {e.message}" if name else e.message, e.hint) if q)
        return out

    try:
        for i, (name, *rest) in enumerate(jobs):
            tell(i / len(jobs), name or jobs[i][1][1])
            keep(i, leave(hidden, lambda name=name, rest=rest: film(name, *rest)))
    finally:
        if held:
            held.__exit__(None, None, None)


def _open(on: str, device: str, app: str | None, locale: str | None) -> None:
    if not app:
        return
    if on == "ios":
        said = ["-AppleLanguages", f"({locale.split('-')[0]})", "-AppleLocale", locale.replace("-", "_")] if locale else []
        ios.simctl("launch", "--terminate-running-process", device, app, *said)
    else:
        if not re.fullmatch(r"[\w.]+", app):
            raise UserError(f"Not the name of an app: {app}")
        android.shell(device, f"am force-stop {app}; monkey -p {app} -c android.intent.category.LAUNCHER 1")


def _picture(on: str, device: str) -> bytes:
    return ios.picture(device) if on == "ios" else android.picture(device)
