"""The recording log: when and where every tap happened, kept beside the asset as the analysis `taps`."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Asset, Project, new_id
from . import secrets

Point = tuple[float, float, float]  # seconds, x, y


@dataclass
class Shot:
    """A still that was just taken."""

    label: str
    png: bytes
    size: tuple[int, int]
    boxes: list[dict[str, Any]]  # {label, box, kind}, box as shares of the picture
    scale: float  # pixels per point
    element: bool = False
    whole: bool = False


@dataclass
class Film:
    """What a recorder hands back; the video file is written already."""

    log: dict[str, Any]
    length: float
    size: tuple[int, int]
    pointer: list[Point] = field(default_factory=list)  # the mouse, x and y as fractions of the picture
    notes: list[str] = field(default_factory=list)
    smooth: list[float] = field(default_factory=list)  # different pictures per second in each scroll
    shots: list[Shot] = field(default_factory=list)
    failed: str | None = None  # stills: why some are missing
    cleaned: bool = False  # it has left the recorder through leave(); nothing else is ever saved


READABLE = "as readable text"  # in every note about a private value that can be seen
PRESSING = (READABLE, "real server")  # notes with these words come first and are never left out
LABEL = 80  # letters of a text on the screen that are kept


def pressing(note: str) -> bool:
    return any(q in note for q in PRESSING)


def leave(hidden: dict[str, str], work: Callable[[], Film]) -> Film:
    """The one way out of every recorder: whatever comes back, and whatever goes wrong, leaves without the private values. Texts are cut
    only here, after that: the half of a value would not be recognised. hidden: the values by the names of their variables."""
    values = list(hidden.values())
    try:
        raw = work()
    except UserError as e:
        raise UserError(secrets.scrub(e.message, values), secrets.scrub(e.hint, values)) from None
    except Exception as e:  # from another program or library: its text would go into the job and the report file as it is
        said, q = [], e
        while q is not None and len(said) < 10:
            said.append(str(q))
            q = q.__cause__ or q.__context__
        if secrets.scrub(said, values) == said:
            raise
        raise UserError(f"The recording stopped: {type(e).__name__}: {secrets.scrub(str(e), values)[:500]}") from None
    film: Film = secrets.scrub(replace(raw), values)
    film.notes = list(film.notes)
    for was, s in zip(raw.shots, film.shots, strict=True):
        if shown := secrets.found([b["label"] for b in was.boxes], hidden):
            film.notes.append(f"The still \"{s.label}\" shows the value of {', '.join(shown)} {READABLE}. It is left out of the log, but it is in the picture: do not publish it, or take it again with that part hidden")
        for b in s.boxes:
            b["label"] = b["label"][:LABEL]
    for c in film.log.get("clicks", []):
        if "name" in c:
            c["name"] = c["name"][:LABEL]
    film.notes = sorted(dict.fromkeys(film.notes), key=lambda n: not pressing(n))
    film.cleaned = True
    return film


def _file(folder: Path, asset: str, what: str) -> Path:
    return folder / "analysis" / asset / f"{what}.json"


def load(folder: Path, asset: str) -> dict[str, Any] | None:
    """The log of a recording: {pointer, size, clicks, actions}, or None."""
    f = _file(folder, asset, "taps")
    return json.loads(f.read_text()) if f.exists() else None


def recipe(folder: Path, asset: str) -> dict[str, Any] | None:
    """How a recording was made, so that it can be made again."""
    f = _file(folder, asset, "recording")
    return json.loads(f.read_text()) if f.exists() else None


def save(folder: Path, doc: Project, asset: Asset, log: dict[str, Any], how: dict[str, Any] | None = None, pointer: Sequence[Point] = ()) -> str | None:
    """Store the log, the recipe and, for a mouse, the motion track that media tool detect_cursor would have made."""
    f = _file(folder, asset.id, "taps")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(log, ensure_ascii=False))
    if how:
        _file(folder, asset.id, "recording").write_text(json.dumps(how, ensure_ascii=False))
    if len(pointer) < 2:
        return None
    tid, n = new_id("mt"), len(pointer)
    t, x, y = zip(*pointer)
    doc.tracks_data[tid] = {
        "name": f"{asset.name} pointer", "kind": "point", "ref_t": round(t[0], 4), "t": [round(q, 4) for q in t], "x": [round(q, 5) for q in x], "y": [round(q, 5) for q in y],
        "scale": [1.0] * n, "rotation": [0.0] * n, "asset": asset.id,
    }  # fmt: skip
    return tid


def find(log: dict[str, Any], label: str, nth: int = 1) -> dict[str, Any] | None:
    """The nth tap with this label; upper and lower case are the same."""
    hits = [c for c in log.get("clicks", []) if str(c.get("label", "")).casefold() == label.casefold()]
    return hits[nth - 1] if 0 < nth <= len(hits) else None


def _marks(log: dict[str, Any]) -> list[tuple[tuple[str, str, int], float]]:
    """Every named moment: taps by their own time, other actions by their start."""
    seen: dict[tuple[str, str], int] = {}
    out = []
    moments = [("tap", c.get("label"), c["t"]) for c in log.get("clicks", [])] + [(a["do"], a.get("label"), a["t"]) for a in log.get("actions", []) if a["do"] != "tap"]
    for do, label, t in sorted(moments, key=lambda q: q[2]):
        if label:
            k = (do, str(label).casefold())
            seen[k] = seen.get(k, 0) + 1
            out.append(((*k, seen[k]), float(t)))
    return out


def matches(old: dict[str, Any], new: dict[str, Any]) -> tuple[list[tuple[float, float, str]], list[str]]:
    """Moments both takes have, as (old time, new time, label) in order, and the labels of old taps the new take does not have."""
    there = dict(_marks(new))
    both: list[tuple[float, float, str]] = []
    gone: list[str] = []
    for k, t in _marks(old):
        if k in there and (not both or there[k] > both[-1][1] + 1e-3):
            if not both or t > both[-1][0] + 1e-3:
                both.append((t, there[k], k[1]))
        elif k[0] == "tap" and k not in there:
            gone.append(k[1])
    return both, gone


# ---------------------------------------------------------------- stills


def shot_name(label: str, variant: dict[str, Any], alone: bool) -> str:
    """The label; with several languages, sizes or themes in the project also which one it is, so that every name is found again."""
    parts = [str(variant[k]) for k in ("locale", "size") if variant.get(k)] + (["dark"] if variant.get("dark") else [])
    return label if alone or not parts else f"{label} {' '.join(parts)}"


def save_shot(folder: Path, asset: Asset, label: str, variant: dict[str, Any], boxes: list[dict[str, Any]], how: dict[str, Any] | None = None, **more: Any) -> None:
    """Mark an asset as a still of a real screen. variant: {locale, size, dark, on}. boxes: [{label, box, kind}], box as shares of the picture.
    Stored like the log of a recording (analysis `taps`), so everything that reads boxes there reads these too."""
    asset.tags = ["shot", *(str(variant[k]) for k in ("on", "locale", "size") if variant.get(k)), *(["dark"] if variant.get("dark") else [])]
    asset.info = {**asset.info, "shot": {"label": label, **variant, **more}}
    f = _file(folder, asset.id, "taps")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pointer": "touch" if more.get("touch", True) else "mouse", "size": [asset.width, asset.height], "clicks": [], "actions": [], "boxes": boxes, "label": label, "variant": variant}, ensure_ascii=False))
    if how:
        _file(folder, asset.id, "recording").write_text(json.dumps(how, ensure_ascii=False))


def shots(doc: Project, label: str | None = None, **variant: Any) -> list[Asset]:
    """The stills of a project, newest last; by label (upper and lower case are the same) and by locale=, size=, dark=, on=."""
    out = []
    for a in doc.assets.values():
        s = a.info.get("shot")
        if s and (label is None or str(s["label"]).casefold() == label.casefold()) and all(s.get(k) == v for k, v in variant.items()):
            out.append(a)
    return out


def box_of(log: dict[str, Any], label: str, nth: int = 1) -> list[float] | None:
    """Where an element of a still is, by its words: exactly, else the shortest text that contains them."""
    want = label.casefold().strip()
    named = [(str(b.get("label", "")).casefold().strip(), b["box"]) for b in log.get("boxes", [])]
    hits = [b for n, b in named if n == want] or [b for n, b in sorted(named, key=lambda q: len(q[0])) if want in n]
    return hits[nth - 1] if 0 < nth <= len(hits) else None
