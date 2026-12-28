"""Markers and shot lists as .csv, for spreadsheets and production notes."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Project, Sequence
from ..core.retime import is_plain
from ..core.timeline import source_range
from . import dispatch as dx


def write_csv(doc: Project, seq: Sequence, path: Path, what: str = "markers") -> dict[str, Any]:
    if what not in ("markers", "shots"):
        raise UserError(f"options.list is 'markers' or 'shots', not {what!r}")
    g = dx.Grid(seq.fps)
    rows: list[list[Any]]
    if what == "markers":
        if not seq.markers:
            raise UserError("The sequence has no markers", 'options={"list": "shots"} writes the shot list instead')
        head = ["#", "timecode", "seconds", "duration", "kind", "name", "note", "color"]
        rows = [[i, g.tc(g.f(m.t)), round(m.t, 3), round(m.duration, 3), m.kind, m.name, m.note, m.color] for i, m in enumerate(sorted(seq.markers, key=lambda m: m.t), 1)]
    else:
        head = ["#", "track", "clip", "name", "kind", "file", "start", "end", "duration", "source_in", "source_out", "speed", "transition_in", "enabled", "note"]
        rows = []
        for tr in seq.tracks:
            for q in dx.lay_out(seq, tr):
                c = q.clip
                a = doc.assets.get(c.asset or "")
                src: list[Any] = ["", ""]
                speed: Any = ""
                if a and c.kind in ("video", "audio") and a.kind != "image":
                    m = dx.media_of(a)
                    sg = dx.Grid(a.fps or seq.fps)
                    src = [sg.tc(round(m.start * sg.rate) + dx.first_frame(t, sg.fps)) for t in source_range(c)]
                    r = c.retime
                    speed = "freeze" if r.freeze is not None else "ramp" if r.ramp or r.remap is not None else f"{'-' if r.reverse else ''}{r.speed:g}x" if not is_plain(r) else "1x"
                rows.append([len(rows) + 1, tr.id, c.id, dx.clip_name(doc, c), c.kind, a.path if a else "", g.tc(q.f0), g.tc(q.f1), round(q.n / g.fps, 3), *src, speed, c.transition_in.type if c.transition_in else "", "yes" if c.enabled else "no", c.note or ""])
        if not rows:
            raise UserError("The sequence has no clips")
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # the BOM makes Excel read accents correctly
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([_plain(x) for x in r] for r in rows)
    return {"path": str(path), "list": what, "rows": len(rows)}


def _plain(x: Any) -> Any:
    """Text a spreadsheet would run as a formula gets a leading apostrophe."""
    return f"'{x}" if isinstance(x, str) and x[:1] in "=+@" and len(x) > 1 else x
