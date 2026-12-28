"""Many stills from one design: all sequences, or a template with one row per picture, each also laid out for other sizes."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Project, Sequence
from ..core.places import Place, find, named_size, place
from .layout import relay


@dataclass
class Still:
    """One picture to make."""

    seq: str
    name: str
    time: float
    size: str = ""  # as it was asked for: a place or WxH
    place: Place | None = None
    row: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- planning


def _size(v: str) -> tuple[int, int]:
    if q := named_size(v):
        return q
    m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)", v.strip())
    if not m:
        place(v)  # says which names are close
    w, h = (int(q) for q in m.groups())  # type: ignore[union-attr]
    if not (16 <= w <= 8192 and 16 <= h <= 8192):
        raise UserError(f"{v} is out of range", "16 to 8192 px a side")
    return w, h


def _when(seq: Sequence, time: Any, doc: Project) -> tuple[float, str]:
    from ..core.spoken import seq_time

    cover = next((m.t for m in seq.markers if m.name.strip().lower() == "cover"), None)
    t = cover if cover is not None and time in (0, None, "cover") else seq_time(doc, seq, time or 0)
    coming = [c for tr in seq.tracks if tr.type == "video" for c in tr.clips if c.anim_in and c.start <= t < c.start + c.anim_in.delay + c.anim_in.duration]
    if coming and doc.kind != "photo":
        return t, f"{seq.id}: at {t:g} s {len(coming)} clip(s) are still coming in; time={max(c.start + (c.anim_in.delay + c.anim_in.duration if c.anim_in else 0) for c in coming):.1f} shows them settled"
    return t, ""


def _slots(template: str) -> set[str]:
    from ..ops.templates import load

    t = load(template)
    return {*t["media"], *t["text"]}


def plan(source: Project, sequences: list[str] | str | None, template: str | None, rows: Any, sizes: list[str] | None, time: Any, pattern: str = "") -> tuple[Project, list[Still], list[str]]:
    """A working copy of the project with everything that is needed, and the pictures to take of it. The project itself is not changed."""
    from ..ops.registry import Ed
    from ..ops.templates import _rows, apply_template

    doc = source.model_copy(deep=True)
    notes: list[str] = []
    base: list[tuple[str, dict[str, str]]] = []
    if template:
        table = _rows(rows) if rows is not None else [{}]
        fill = [{k: v for k, v in row.items() if k == "name" or "{" + str(k) not in pattern or k in _slots(template)} for row in table]  # a column may be there only for the file name
        r = apply_template(Ed(doc, doc.seq()), template, rows=fill if rows is not None else None)
        ids = r["sequences"] if rows is not None else [r["sequence"]]
        base = [(sid, {str(k): str(v) for k, v in row.items()}) for sid, row in zip(ids, table)]
        notes += r.get("notes", [])
    elif rows is not None:
        raise UserError("rows needs a template", 'Save the design with {"op":"save_template","name":"..."} and name it: template="..."')
    if sequences:
        ids = [s.id for s in source.sequences.values() if s.end() > 0] if sequences == "all" else [doc.seq(q).id for q in ([sequences] if isinstance(sequences, str) else sequences)]
        base += [(q, {}) for q in ids]
    if not base:
        base = [(doc.seq().id, {})]
    out: list[Still] = []
    for sid, row in base:
        s = doc.seq(sid)
        if s.end() <= 0:
            raise UserError(f"Sequence {sid!r} is empty")
        t, note = _when(s, time, doc)
        notes += [note] if note else []
        name = row.get("name") or (s.name if s.name not in ("Main", "main") else source.name)
        for z in sizes or [""]:
            if not z:
                out.append(Still(sid, name, t, "", None, row))
                continue
            w, h = _size(str(z))
            q = Still(sid, name, t, str(z), find(str(z)), row)
            if (w, h) != (s.width, s.height):
                q.seq = f"{sid}--{w}x{h}"
                if q.seq not in doc.sequences:
                    q.notes = [f"{name}, {z}: {', '.join(said)}" for said in [relay(doc, sid, w, h, q.seq, t)] if said]
            out.append(q)
            notes += q.notes
    return doc, out, list(dict.fromkeys(notes))


FIELDS = "{name} {n} {nn} {size} {w} {h} {project} and the columns of a row"


def names(stills: list[Still], doc: Project, pattern: str | None, folder: Path) -> list[Path]:
    """A file for each picture from a pattern like "{lang}/{nn}-{name}.png". Two pictures never share a file."""
    many_sizes = len({s.size for s in stills}) > 1
    pattern = pattern or ("{size}/{name}" if many_sizes else "{name}")
    ext = re.search(r"\.(png|jpe?g|webp|heic|avif|tiff?)$", pattern, re.IGNORECASE)
    if not ext and re.search(r"\.\w{2,4}$", pattern) and "{" not in pattern[-5:]:
        raise UserError(f"Cannot write {pattern[pattern.rfind('.'):]} files", "Use .png .jpg .webp .heic .avif .tiff, or .pdf for one file with several pages")
    out: list[Path] = []
    for i, s in enumerate(stills, 1):
        q = doc.sequences[s.seq]
        have = {**s.row, "name": s.name, "n": str(i), "nn": f"{i:02d}", "size": s.place.id if s.place else s.size or f"{q.width}x{q.height}", "w": str(q.width), "h": str(q.height), "project": doc.name}
        text = pattern
        for _, key, spec, _ in string.Formatter().parse(pattern):
            if key is None:
                continue
            if key not in have:
                raise UserError(f"The file name pattern has an unknown field {{{key}}}", f"Fields: {FIELDS}{': ' + ', '.join(s.row) if s.row else ''}")
            v = f"{int(have[key]):{spec}}" if spec and have[key].isdigit() else have[key]
            text = text.replace("{" + key + (":" + spec if spec else "") + "}", re.sub(r"[/\\:\x00-\x1f]+", "-", v).strip(". ")[:80] or "picture")
        f = Path(text).expanduser()
        if not ext:
            f = f.with_name(f.name + "." + (s.place.types[0] if s.place else "png"))
        out.append(f if f.is_absolute() else folder / f)
    from ..core.written import key

    all_ = [key(f) for f in out]
    if twice := sorted({str(f) for f in out if all_.count(key(f)) > 1}):  # capitals make no difference on the disk
        raise UserError(f"{len(set(map(str.casefold, twice)))} file name(s) would be used for several pictures, for example {Path(twice[0]).name}", f'Put {{n}}{", {size}" if many_sizes else ""} or a column into the pattern: path="{{nn}}-{{name}}.png". Fields: {FIELDS}')
    return out


def write(a: np.ndarray, f: Path, s: Still, quality: int, max_mb: float | None, dpi: int | None, named: bool, taken: set[str]) -> dict[str, Any]:
    """Save one picture and hold it against the rules of its place. named: the caller gave exactly this file, which may be written over;
    every other name has to be free or ours. taken: names of the other pictures of this call."""
    from ..core.places import picture_faults
    from ..core.written import free, key, moved, remember
    from ..media.images import save_image

    px = a.astype(np.float32) / 255
    if s.place and s.place.alpha == "no" and px[..., 3].min() < 1:
        px[..., :3] = px[..., :3] * px[..., 3:] + (1 - px[..., 3:])
        px[..., 3] = 1
    limit = min([q for q in (max_mb, s.place.max_mb if s.place else None) if q] or [0]) or None
    said: list[str] = []
    want, tmp = f, f.with_name(f".{f.stem}.part{f.suffix}")  # nothing is touched before it is known which file it will be
    try:
        save_image(px, str(tmp), quality, dpi=dpi)
        if limit and tmp.stat().st_size > limit * 1e6:
            if f.suffix.lower() in (".png", ".tif", ".tiff") and px[..., 3].min() >= 0.999 and (not s.place or "jpg" in s.place.types):
                tmp.unlink()
                want, tmp = f.with_suffix(".jpg"), tmp.with_suffix(".jpg")
                said.append(f"saved as JPEG to stay under {limit:g} MB")
            for q in (quality, 86, 78, 68, 55):
                save_image(px, str(tmp), min(q, quality), dpi=dpi)
                if tmp.stat().st_size <= limit * 1e6:
                    break
        f = want if named and want == f else free(want, taken - {key(f)})
        tmp.replace(f)
    finally:
        tmp.unlink(missing_ok=True)
    remember(f)
    taken.add(key(f))
    if other := moved(want, f):
        said.append(other)
    mb = f.stat().st_size / 1e6
    out: dict[str, Any] = {"path": str(f), "size": f"{a.shape[1]}x{a.shape[0]}", "kb": round(mb * 1000)}
    if said:
        out["note"] = "; ".join(said)
    if s.place:
        if bad := [f"{what}: {fix}" for _, what, fix in picture_faults(s.place, a.shape[1], a.shape[0], alpha=bool(px[..., 3].min() < 0.999), mb=mb, ext=f.suffix)]:
            out["refused"] = bad
    elif max_mb and mb > max_mb:
        out["too_large"] = f"{mb:.1f} MB, over the {max_mb:g} MB asked for"
    return out
