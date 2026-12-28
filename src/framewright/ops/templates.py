"""Reusable edits: save a finished sequence as a template with places for media and text, then fill it again, once or for every row of a table."""

from __future__ import annotations

import csv
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

from ..core import hosts
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.locale import read_numbers
from ..core.model import Asset, ChartSpec, Clip, Cover, Project, Sequence, new_id
from ..core.paths import home, projects_dir
from ..core.retime import source_span
from ..media.shown import alike, alone, covers_for
from . import compare, retitle
from ._screen import calm
from .charts import check_spec, facts, refill
from .clips import in_window, place_of, refit
from .private import join, spread
from .registry import Ed, op
from .screen import NAMES, _wipe


def folder() -> Path:
    f = home() / "templates"
    f.mkdir(parents=True, exist_ok=True)
    return f


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not s:
        raise UserError("A template needs a name with letters or digits")
    return s


def load(name: str, fresh: dict[Path, str | None] | None = None) -> dict[str, Any]:
    """fresh: what this edit has saved or removed so far, which reaches the disk only when the edit is kept."""
    f = folder() / f"{_slug(name)}.json"
    if fresh and (new := fresh.get(f)):
        return json.loads(new)
    if not f.exists() or (fresh and f in fresh):
        raise UserError(f"No template {name!r}", f"Saved: {', '.join(sorted(q.stem for q in folder().glob('*.json'))) or 'none yet, save one with op save_template'}")
    return json.loads(f.read_text())


def listing() -> list[dict[str, Any]]:
    out = []
    for f in sorted(folder().glob("*.json")):
        d = json.loads(f.read_text())
        out.append({"id": f.stem, "name": d["name"], "desc": d["note"], "category": f"{d['sequence']['width']}x{d['sequence']['height']}", "seconds": d["seconds"], "media": d["media"], "text": d["text"], **({"charts": d["charts"]} if d.get("charts") else {})})
    return out


def _key(c: Clip, used: set[str], prefix: str) -> str:
    base = re.sub(r"[^\w]+", "_", (c.name or "").strip().lower()).strip("_")
    if not base or "." in (c.name or "") or base in ("text", "title"):  # file names and defaults say nothing about the role
        base = prefix
    k, n = base, 2
    if base == prefix:
        k = f"{prefix}1"
    while k in used:
        k = f"{base.rstrip('0123456789') if base == prefix else base}{n}"
        n += 1
    used.add(k)
    return k


@op("templates")
def save_template(ed: Ed, name: str, note: str = "", keep: list[str] | None = None) -> dict[str, Any]:
    """Save this sequence as a reusable template (kept for all projects). Every picture clip becomes a media slot and every text clip a text
    slot, every chart a slot for its numbers, named after the clip, so give clips telling names first (set name="hero"). keep: clips that stay as they are (logo, end card).
    Music, sound effects, shapes, effects, animation, transitions and timing are part of the template. Fill it with apply_template."""
    s = ed.seq
    if not any(t.clips for t in s.tracks):
        raise UserError("The sequence is empty")
    fixed = {c.id for ref in keep or [] for _, c in ed.select(ref)}
    media: dict[str, Any] = {}
    text: dict[str, Any] = {}
    charts: dict[str, Any] = {}
    used: set[str] = set()
    for t in s.tracks:
        for c in sorted(t.clips, key=lambda q: q.start):
            if c.kind == "sequence":
                raise UserError(f"{c.id} is a nested sequence, which a template cannot carry", "op unnest first")
            if c.id in fixed:
                continue
            if c.kind in ("video", "image") and c.asset:
                a = ed.doc.asset(c.asset)
                media[_key(c, used, "media")] = {"clip": c.id, "seconds": round(c.duration, 2), "at": round(c.start, 2), "was": a.kind}
            elif c.compare:
                k = _key(c, used, "compare")
                for side, q in (("before", c.compare.before), ("after", c.compare.after)):
                    media[f"{k}_{side}"] = {"clip": c.id, "side": side, "seconds": round(c.duration, 2), "at": round(c.start, 2), "was": ed.doc.asset(q.asset).kind}
            elif c.slide:
                k = _key(c, used, "slide")
                for f in SLIDE_WORDS:
                    if v := getattr(c.slide, f):
                        text[f"{k}.{f}"] = {"clip": c.id, "field": f, "sample": v if isinstance(v, str) else " | ".join(" = ".join(map(str, i)) if isinstance(i, (list, tuple)) else str(i) for i in v), "at": round(c.start, 2)}
            elif c.kind == "text" and c.text:
                text[_key(c, used, "text")] = {"clip": c.id, "sample": c.text.text, "at": round(c.start, 2)}
            elif c.chart:
                charts[_key(c, used, "chart")] = {"clip": c.id, "at": round(c.start, 2), "type": c.chart.type, "columns": c.chart.columns, "rows": [r[0] for r in c.chart.rows]}
    loose = {c.group for t in s.tracks for c in t.clips if c.group and c.kind == "shape" and (c.name or "").startswith(("Bar ", "Curve"))}
    if any(c.kind == "text" and c.group in loose for t in s.tracks for c in t.clips):
        ed.warn("A chart here is drawn from loose shapes: other words in its slots change its numbers, not its bars. Put op chart in its place first")
    slots = {q["clip"] for q in media.values()}
    linked = {c.id for t in s.tracks for c in t.clips if c.kind == "audio" and c.group and any(p.group == c.group and p.id in slots for u in s.tracks for p in u.clips)}
    ids = {q for t in s.tracks for c in t.clips for q in c.files() if (q != c.asset and not (c.compare and c.id in slots)) or (c.id not in slots and c.id not in linked)}
    d = {
        "name": name, "note": note, "seconds": round(s.end(), 2), "media": media, "text": text, "charts": charts, "sequence": s.model_dump(mode="json"), "drop": sorted(linked),
        "assets": {i: alone(ed.doc, ed.doc.assets[i]).model_dump(mode="json") for i in ids if i in ed.doc.assets}, "project": ed.doc.id,
        "speech": {i: t for i in ids if i in ed.doc.assets and (t := tx.load(ed.doc, i))},  # captions and tied edits need the words
    }  # fmt: skip
    f = folder() / f"{_slug(name)}.json"
    fresh = not f.exists()
    ed.files[f] = json.dumps(d, ensure_ascii=False)
    return {"template": f.stem, "saved": "new" if fresh else "replaced the earlier one", "media_slots": {k: f"{v['seconds']} s at {v['at']}" for k, v in media.items()}, "text_slots": {k: v["sample"][:60] for k, v in text.items()}, **({"chart_slots": {k: f"{v['type']} of {', '.join(v['columns'][1:])} for {', '.join(map(str, v['rows'][:8]))}" for k, v in charts.items()}} if charts else {})}


@op("templates")
def remove_template(ed: Ed, name: str) -> dict[str, Any]:
    """Delete a saved template."""
    load(name, ed.files)
    ed.files[folder() / f"{_slug(name)}.json"] = None
    return {"removed": _slug(name)}


def _rows(rows: Any) -> list[dict[str, Any]]:
    if isinstance(rows, str):
        p = Path(rows).expanduser()
        if not p.exists():
            raise UserError(f"File not found: {p}", "rows is a .csv or .json path, or a list of {slot: value}")
        if p.suffix.lower() == ".json":
            rows = json.loads(p.read_text())
        else:
            with p.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f, dialect=csv.Sniffer().sniff(p.read_text(encoding="utf-8-sig")[:4000], ",;\t")))
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise UserError("rows must hold at least one row of {slot: value}")
    return rows


@op("templates")
def apply_template(ed: Ed, name: str, media: dict[str, Any] | list[Any] | None = None, text: dict[str, Any] | None = None, sequence: str | None = None, rows: Any = None, replace: bool = False, charts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Make a new sequence from a saved template. media: {slot: asset} or a list in slot order; an entry may be {"asset":..., "src_in":...}.
    text: {slot: "words"}. Slots you leave out keep their sample text; media slots must all be filled. sequence: name for the new sequence.
    charts: {slot: data} as in op chart, or plain values in the order of the rows; a chart without new data keeps its numbers.
    rows: a .csv/.json path or a list, one finished sequence per row; columns are slot names (media columns hold asset ids, names or paths;
    chart columns "12;15;9", "Mon=12;Tue=15" or a file; "sales.Mon" sets one number, "sales.title" its title) plus an optional "name". Then export(versions="all") writes them all. replace=true rebuilds sequences of the same name in place: after a
    change to the design, save_template again and repeat this call."""
    t = load(name, ed.files)
    todo = _rows(rows) if rows is not None else [{}]
    made = []
    for n, row in enumerate(todo, 1):
        m, x, g = _fill(t, media, text, row, n if rows is not None else 0, charts)
        made.append(_build(ed, t, m, x, str(row.get("name") or sequence or t["name"]) + (f" {n}" if rows is not None and not row.get("name") else ""), replace, g, Path(rows).expanduser().resolve().parent if isinstance(rows, str) else None))
    return made[0] if rows is None else {"sequences": [q["sequence"] for q in made], "count": len(made), **({"notes": notes} if (notes := [q for r in made for q in r.get("notes", [])][:12]) else {})}


def _fill(t: dict[str, Any], media: Any, text: dict[str, str] | None, row: dict[str, Any], n: int, charts: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    where = f"Row {n}: " if n else ""
    slots = list(t["media"])
    m = dict(zip(slots, media)) if isinstance(media, list) else dict(media or {})
    if isinstance(media, list) and len(media) > len(slots):
        raise UserError(f"{where}{len(media)} media for {len(slots)} slots", f"Slots: {', '.join(slots)}")
    x = dict(text or {})
    known_charts = t.get("charts", {})
    g: dict[str, Any] = dict(charts or {})
    for k, v in row.items():
        if k == "name" or v in (None, ""):
            continue
        if k in t["media"]:
            m[k] = v
        elif k in t["text"]:
            x[k] = str(v)
        elif k in known_charts or k.split(".")[0] in known_charts:
            g[k] = v
        else:
            raise UserError(f"{where}the template has no slot {k!r}", f"Media: {', '.join(t['media']) or 'none'}. Text: {', '.join(t['text']) or 'none'}" + (f". Charts: {', '.join(known_charts)}" if known_charts else ""))
    if bad := [k for k in g if k not in known_charts and k.split(".")[0] not in known_charts]:
        raise UserError(f"{where}no chart slot {', '.join(map(repr, bad))}", f"Chart slots: {', '.join(known_charts) or 'none'}")
    for given, known, what in ((m, t["media"], "media"), (x, t["text"], "text")):
        if bad := [k for k in given if k not in known]:
            raise UserError(f"{where}no {what} slot {', '.join(map(repr, bad))}", f"{what.capitalize()} slots: {', '.join(known) or 'none'}")
    if lost := [k for k in slots if k not in m]:
        raise UserError(f"{where}media slots without media: {', '.join(lost)}", "They need: " + ", ".join(f"{k} ({t['media'][k]['seconds']} s)" for k in lost))
    return m, x, g


SLIDE_WORDS = ("kicker", "heading", "text", "number", "author", "items")
CHART_WORDS = ("title", "note", "source", "highlight", "goal", "versus", "previous")


def _chart(c: Clip, k: str, given: dict[str, Any], folder: Path | None) -> list[str]:
    """A chart slot takes whole new data, single numbers (sales.Mon) or its words (sales.title). Returns how the numbers were read, where that was not clear."""
    s = c.chart
    assert s
    notes: list[str] = []
    parts = {q[len(k) + 1 :]: v for q, v in given.items() if q.startswith(k + ".")}
    try:
        if k in given:
            v = given[k]
            if isinstance(v, dict) and "data" in v:
                parts = {**{q: w for q, w in v.items() if q != "data"}, **parts}
                v = v["data"]
            s = refill(s, v, folder, notes)
        d = s.model_dump(mode="json")
        cells = {}
        for q, v in parts.items():
            if q in CHART_WORDS:
                d[q] = v if q not in ("goal", "previous") else _number(v, q, s.lang, notes)
            else:
                cells[q] = v
        if cells:
            names = [str(r[0]) for r in s.rows]
            if bad := next((q for q in cells if q not in names and not (len(names) == 1 and q in s.columns)), None):
                raise UserError(f"{k} has no row {bad!r}", f"Rows: {', '.join(names)}. Its words: {', '.join(CHART_WORDS)}")
            rows = [[r[0], *[cells[r[0]] if j == 0 and r[0] in cells else cells.get(s.columns[j + 1], v) if len(names) == 1 else v for j, v in enumerate(r[1:])]] for r in s.rows]
            d["rows"] = refill(s, {"columns": list(s.columns), "rows": rows}, notes=notes).rows
            d["file"] = None
        s = ChartSpec.model_validate(d)
        check_spec(s)
    except UserError as e:
        raise UserError(f"Chart {k}: {e.message}", e.hint) from None
    c.chart = s
    return notes


def _number(v: Any, what: str, lang: str, notes: list[str]) -> float | None:
    got = read_numbers([v], lang)
    if got is None:
        raise UserError(f"{what}: {v!r} is not a number", 'Like 5000 or "1.299,50 lei"')
    if got.guess:
        notes.append(f"{what}: {got.guess}")
    return got.values[0]


def _asset(ed: Ed, v: Any) -> Asset:
    try:
        return ed.doc.asset(str(v))
    except UserError:
        p = Path(str(v)).expanduser()
        if not p.exists():
            raise
        from ..media.probe import probe

        a = next((q for q in ed.doc.assets.values() if q.path == str(p.resolve())), None) or probe(str(p.resolve()))
        ed.doc.assets[a.id] = a
        return a


def _covered_since(project: str | None, i: str, a: dict[str, Any]) -> dict[str, Any]:
    """A file of a template with the covers it got in its own project after the template was saved."""
    f = projects_dir() / str(project) / "project.json"
    if not project or not f.is_file():
        return a
    doc = Project.model_validate_json(f.read_text())
    if (now := doc.assets.get(i)) is None or now.path != a["path"]:
        return a
    q = alone(doc, now)
    return {**a, "covers": [c.model_dump(mode="json") for c in q.covers], "private": q.private} if q.covers else a


def _build(ed: Ed, t: dict[str, Any], media: dict[str, Any], text: dict[str, str], title: str, replace: bool = False, charts: dict[str, Any] | None = None, folder: Path | None = None) -> dict[str, Any]:
    s = Sequence.model_validate(t["sequence"])
    base = _slug(title)
    sid, n = base, 2
    if replace and base in ed.doc.sequences:
        if base == ed.seq.id:
            raise UserError(f"Sequence {base!r} is the one this edit works on, so it cannot be replaced", "Run the edit on another sequence, for example the one the template was saved from")
        del ed.doc.sequences[base]
    while sid in ed.doc.sequences:
        sid = f"{base}-{n}"
        n += 1
    s.id, s.name = sid, title
    for i, a in t["assets"].items():
        a = _covered_since(t.get("project"), i, a)
        have = next((q for q in ed.doc.assets.values() if q.path == a["path"]), None)
        if have is not None and a.get("covers"):  # what the template hides stays hidden here too
            cs, _, _ = join(covers_for(ed.doc, have), [Cover.model_validate(c) for c in a["covers"]])
            spread(ed.doc, have, cs, next((q.private for q in alike(ed.doc, have) if q.private), a.get("private") or {}))
        if have is None:
            if not Path(a["path"]).exists():
                raise UserError(f"The template uses {a['name']}, which is no longer at {a['path']}", "Put the file back, or save the template again")
            have = Asset.model_validate({**a, "id": i if i not in ed.doc.assets else new_id("a")})
            ed.doc.assets[have.id] = have
        if (t0 := t.get("speech", {}).get(i)) and not tx.path_for(ed.doc, have.id).exists():
            tx.save(ed.doc, have.id, t0)
            ed.made.append(tx.path_for(ed.doc, have.id))
        if have.id != i:
            raw = s.model_dump_json().replace(f'"{i}"', f'"{have.id}"')
            s = Sequence.model_validate_json(raw)
    by_clip = {q["clip"]: k for k, q in t["media"].items()} | {q["clip"]: k for k, q in t["text"].items()} | {q["clip"]: k for k, q in t.get("charts", {}).items()}
    notes: list[str] = []
    done: set[str] = set()
    for g in retitle.groups(ed.doc, s) if text else []:  # a designed title is made again, so that its boxes and rings fit the new words and numbers
        want = {c.text.text: text[by_clip[c.id]] for c in g.clips if c.text and by_clip.get(c.id) in text}
        if want and set(want) <= set(retitle.pieces(g.fields)):
            done |= {c.id for c in [*g.clips, *retitle.remake(ed.doc, s, g, retitle.swap(g.fields, lambda q, _k, want=want: want.get(q, q)))]}
    for tr in s.tracks:
        tr.clips = [c for c in tr.clips if c.id not in t["drop"]]
        for c in tr.clips:
            k = by_clip.get(c.id)
            if k in media and c.kind in ("video", "image"):
                v = media[k] if isinstance(media[k], dict) else {"asset": media[k]}
                a = _asset(ed, v.get("asset"))
                if a.kind not in ("video", "image"):
                    raise UserError(f"Slot {k!r} needs a picture or a video, and {a.name} is {a.kind}")
                e2 = dataclasses.replace(ed, seq=s)
                held = place_of(e2, c) if c.device or c.size is not None and in_window(e2, c) else None  # a device or a cell of a layout keeps its place
                if _wipe(e2, c, NAMES):  # taps and close-ups belong to the recording they were made for
                    calm(e2, c)
                    notes.append(f"{k}: the taps, pointer and zooms made for the old recording are gone; op screen_polish or taps makes those of the new one")
                c.asset, c.kind, c.src_in = a.id, "image" if a.kind == "image" else "video", float(v.get("src_in", 0))  # type: ignore[assignment]
                if held:
                    refit(e2, c, held)
                elif c.size is not None or c.fit == "none":  # framing that was worked out for the old footage
                    c.fit, c.size = "cover", None
                    c.transform.x, c.transform.y = "50%", "50%"
                    if c.transform.scale != 1:
                        c.transform.scale = 1.0
                if a.kind == "video":
                    need = source_span(c)
                    if "src_in" not in v and a.duration > need * 1.5:
                        c.src_in = round(min(a.duration - need, a.duration * 0.15), 3)
                    if a.duration - c.src_in < need - 0.02:
                        c.retime.speed = max(0.05, round((a.duration - c.src_in) / c.duration, 4))
                        notes.append(f"{k}: {a.name} is short, slowed to {c.retime.speed:.2f}x")
            elif c.compare and any(q["clip"] == c.id for q in t["media"].values()):
                for name, q in t["media"].items():
                    if q["clip"] == c.id:
                        v = media[name] if isinstance(media[name], dict) else {"asset": media[name]}
                        a = _asset(ed, v.get("asset"))
                        if a.kind not in ("video", "image"):
                            raise UserError(f"Slot {name!r} needs a picture or a video, and {a.name} is {a.kind}")
                        notes += compare.refill(ed, c, q["side"], a, float(v.get("src_in", 0)))
                got = compare.line_up(ed, c.compare, c.duration)
                notes.append(f"{c.name}: {got['aligned']}" + (f", {got['why']}" if "why" in got else ""))
            elif c.slide:
                for name, q in t["text"].items():
                    if q["clip"] == c.id and name in text:
                        v: Any = text[name]
                        if q["field"] == "items":
                            v = v if isinstance(v, list) else [p.strip() for p in re.split(r"\s*(?:\||\n)\s*", v) if p.strip()]
                            v = [[x.strip() for x in p.split("=", 1)] if isinstance(p, str) and "=" in p else p for p in v]
                        setattr(c.slide, q["field"], v)
            elif c.chart and k and any(q == k or q.startswith(k + ".") for q in charts or {}):
                notes += [f"{k}: {q}" for q in _chart(c, k, charts or {}, folder)]
                notes += [f"{k}: {q}" for q in facts(Ed(ed.doc, s), c).get("notes", [])]
            elif k in text and c.text and c.id not in done:
                c.text.text = text[k]
                c.text.spans = []
                c.text.fit, c.text.max_width = True, c.text.max_width or "86%"
    fresh = {c.id: new_id("c") for tr in s.tracks for c in tr.clips}
    s = hosts.renamed(s, fresh)
    ed.doc.sequences[sid] = s
    ed.touched += list(fresh.values())
    if bad := tl.validate(ed.doc):
        raise UserError(f"The filled template is inconsistent: {'; '.join(bad[:3])}")
    return {"sequence": sid, "duration": round(s.end(), 2), "size": f"{s.width}x{s.height}", **({"notes": notes} if notes else {})}
