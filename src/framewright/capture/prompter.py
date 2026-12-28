"""A page that rolls a script at speaking speed, in step with a recording."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from ..core.errors import UserError

HINT = {"en": "Space: start and stop. Up, down: speed. Left, right: back, forward. + and -: size. M: mirror. F: full screen", "ro": "Spațiu: pornește și oprește. Sus, jos: viteza. Stânga, dreapta: înapoi, înainte. + și -: mărimea. M: oglindă. F: ecran întreg"}


def seconds(script: str, wpm: float) -> float:
    """How long it takes to say, with a breath at the start and the end."""
    parts = [p for p in re.split(r"(?<=[.!?…])\s+|\n+", script.strip()) if p.strip()]
    return round(sum(len(p.split()) + 0.6 for p in parts) / wpm * 60 + 2.0, 1)


def write(path: Path, script: str, wpm: float = 140, lang: str = "en", length: float = 0, start_ms: int = 0, mirror: bool = False) -> Path:
    """start_ms: the moment (in milliseconds since 1970) at which the text starts to roll; 0 waits for the space bar."""
    if not script.strip():
        raise UserError("The script is empty", "script is the text to read aloud")
    if not 60 <= wpm <= 260:
        raise UserError(f"{wpm:g} words a minute is not a speaking speed", "Calm is 120, normal 140, quick 170")
    fill = {
        "lang": html.escape(lang), "title": "Teleprompter", "script": json.dumps(script.strip(), ensure_ascii=False).replace("</", "<\\/"), "wpm": f"{wpm:g}", "seconds": f"{length:g}", "start": str(start_ms), "mirror": "true" if mirror else "false", "hint": HINT.get(lang, HINT["en"]),
    }  # fmt: skip
    page = (Path(__file__).parent / "prompter.html").read_text()
    path.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], page))
    return path
