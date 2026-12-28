"""Charts that keep their data: one clip, drawn from its rows, changed or read again from its file with one call."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..core import locale
from ..core import timeline as tl
from ..core import transcript as tx
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import ChartSpec, Clip, Project, Sequence
from ..core.timecode import snap
from ..library import chart_data as cd
from ..library.chart_colors import clash, contrast, luminance
from .fields import POSITIONS
from .registry import Ed, op

FORMS = ("money", "percent", "unit", "decimals")
CARD = {"dark": "#15171CF2", "light": "#FFFFFFF5"}
Kind = Literal["bar", "column", "line", "area", "donut", "progress", "number", "table", "race"]


def brand_look(doc: Project) -> tuple[list[str], str | None, str | None]:
    """Colours, text font and heading font of the brand kit."""
    c = doc.brand.get("colors") if doc.brand else None
    if isinstance(c, dict):
        first = [c[k] for k in ("accent", "primary", "main") if c.get(k)][:1] or list(c.values())[:1]
        colors = first + [c[k] for k in ("secondary", "accent2") if c.get(k)]
    else:
        colors = list(c or [])[:2]
    f = (doc.brand.get("fonts") if doc.brand else None) or {}
    f = {"heading": f[0], "body": f[-1]} if isinstance(f, (list, tuple)) and f else {"heading": f, "body": f} if isinstance(f, str) else f if isinstance(f, dict) else {}
    f = {k: v.get("family") if isinstance(v, dict) else v for k, v in f.items()}
    pick = lambda *ks: next((str(f[k]) for k in ks if f.get(k)), None)  # noqa: E731
    head = pick("heading", "display", "title", "headline", "primary")
    return [to_hex(parse_color(q)) for q in colors], pick("body", "text", "secondary") or head or doc.font, head


def spoken_here(ed: Ed, words: str = "") -> str:
    """The language numbers and dates are written in when nobody says: that of the charts, the words or the speech in this project."""
    for s in [ed.seq, *ed.doc.sequences.values()]:
        for t in s.tracks:
            for c in t.clips:
                if c.chart and c.chart.rows:
                    return c.chart.lang
    if (own := str(ed.doc.brand.get("language") or "")) and own.split("-")[0].lower() in locale.FORMS:
        return locale.language(own)
    text = " ".join([words, *(c.text.text for t in ed.seq.tracks for c in t.clips if c.text), *(f"{c.compare.before.label} {c.compare.after.label}" for t in ed.seq.tracks for c in t.clips if c.compare)]).lower()
    if re.search(r"[ășțţş]|\b(și|pentru|săptămâna|comenzi|vânzări|luni|lei|din|este|înainte|după)\b", text):
        return "ro"
    for t in ed.seq.tracks:
        for c in t.clips:
            if c.asset and (got := (tx.load(ed.doc, c.asset) or {}).get("lang")) and str(got).split("-")[0] in locale.FORMS:
                return locale.language(got)
    return "en"


def _behind(ed: Ed, t: float) -> tuple[str, bool]:
    """The colour a chart would stand on, and whether that ground is calm enough to go without a card."""
    under = [c for tr in ed.seq.tracks if tr.type == "video" and not tr.hidden for c in tr.clips if c.enabled and c.start <= t < c.end and c.kind not in ("null", "adjustment", "captions", "text")]
    if not under:
        return to_hex(parse_color(ed.seq.background)[:3] + (1.0,)), True
    top = under[-1]
    if top.kind == "solid" and isinstance(top.color, str) and top.size is None and top.opacity == 1.0 and top.transform.scale == 1.0:
        return to_hex(parse_color(top.color)[:3] + (1.0,)), True
    if ed.grab is None:
        return "#808080", top.kind == "gradient"
    f = ed.grab(ed.doc, ed.seq.id, [t], 160)[0][..., :3].astype(np.float32)
    f = f[f.shape[0] // 6 : -f.shape[0] // 6 or None]
    c = f.reshape(-1, 3).mean(0) / 255
    calm = top.kind in ("gradient", "solid", "generator") and float(f.mean(2).std()) < 26
    return to_hex((float(c[0]), float(c[1]), float(c[2]), 1.0)), calm


def check_rows(s: ChartSpec) -> None:
    """Rows as the drawing needs them, also when they were written into the clip without op chart."""
    for i, r in enumerate(s.rows, 1):
        if not r or len(r) > len(s.columns):
            raise UserError(f"Row {i} of the chart has {len(r)} cells under {len(s.columns)} column names", 'columns=["day","orders"], rows=[["Mon",12],["Tue",15]]; op chart(clip, data=...) sets both')
        if odd := [v for v in r[1:] if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))) and not (s.type == "table" and isinstance(v, str))]:
            raise UserError(f"Row {i} of the chart ({r[0]}): {odd[0]!r} is not a number", 'rows hold plain numbers or null: ["Mon", 1299.5]. Op chart(clip, data=...) also reads written ones: "1.299,50 lei"')


def check_spec(s: ChartSpec) -> None:
    """What this form cannot say honestly, with the form that can."""
    check_rows(s)
    vals = [v for r in s.rows for v in r[1:] if isinstance(v, (int, float))]
    cols = len(s.columns) - 1
    if not s.rows:
        raise UserError("A chart needs data", cd.SHAPES)
    if s.type != "table" and not vals:
        raise UserError("There is no number in the data")
    if s.base is not None and s.type != "line":
        raise UserError(f"A {s.type} chart always starts at zero: its lengths are what is compared", 'Small differences between large numbers show in type="line", whose axis may start elsewhere, or as change in type="number"')
    if s.type == "donut":
        if any(v < 0 for v in vals):
            raise UserError("A donut shows parts of a whole, and a part cannot be negative", 'Use type="bar"')
        if cols > 1:
            raise UserError(f"A donut shows one column, and there are {cols}: {', '.join(s.columns[1:])}", "Choose with values=\"...\", or use type=\"column\" with stacked=true")
        f = {**s.formats.get(s.columns[1], {}), **{k: v for k, v in s.format.items() if not isinstance(v, dict)}, **(s.format.get(s.columns[1]) if isinstance(s.format.get(s.columns[1]), dict) else {})}
        if f.get("percent") and sum(vals) > 100.5:
            raise UserError(f"The parts add up to {sum(vals):g} %, which is more than a whole", 'Use type="bar" when answers may overlap')
        if not sum(vals):
            raise UserError("All parts are zero")
    if s.type == "progress":
        percent = {**s.formats.get(s.columns[1], {}), **s.format}.get("percent")
        if cols > 2:
            raise UserError("Progress takes a value and, as a second column, its goal", f"Columns: {', '.join(s.columns[1:])}. Choose with values=[...]")
        if cols == 1 and s.goal is None and not percent:
            raise UserError("Progress towards what?", 'Give goal=5000, a second column with the goal of each row, or format={"percent": true}')
        aims = [r[2] for r in s.rows if len(r) > 2] if cols == 2 else [s.goal] if s.goal is not None else []
        if any(not a or a <= 0 for a in aims):
            raise UserError("Every goal must be above zero")
        if any(v < 0 for v in vals):
            raise UserError("Progress cannot be negative")
        if s.ring and len(s.rows) > 1:
            raise UserError("A ring shows one value", "Leave ring out for several, or make one chart each")
    if s.stacked and any(v < 0 for v in vals):
        raise UserError("Negative numbers cannot be stacked", "Leave stacked out: the columns then stand side by side")
    if s.type == "area" and cols > 1 and any(v < 0 for v in vals):
        raise UserError("Areas lie on top of each other, which negative numbers cannot", 'Use type="line"')
    if s.type == "race" and (cols < 2 or len(s.rows) < 2):
        raise UserError("A race needs one row per moment and one column per competitor", 'data=[["year","Ana","Ion"],["2024",10,30],["2025",60,40]]')
    if s.type == "race" and any(v < 0 for v in vals):
        raise UserError("A race starts at zero and cannot show negative numbers", 'Use type="line"')
    if s.type in ("line", "area") and len(s.rows) < 2:
        raise UserError("A line needs at least two rows", 'One value: type="number"')
    if s.type in ("bar", "column") and cols > 4 and not s.stacked:
        raise UserError(f"{cols} bars for each row cannot be told apart on a phone", 'Choose up to 4 columns with values=[...], use stacked=true, type="line" or type="table"')
    if s.type in ("bar", "column", "line", "area") and cols > 8:
        raise UserError(f"{cols} series are more than anyone can tell apart", "Choose with values=[...], at most 8")
    if s.type == "number" and all(v is None for v in s.rows[-1][1:]):
        raise UserError(f"There is no number for the newest row, {s.rows[-1][0]}", "Fill it, or leave that row out: the one before it is then shown as the current one")
    if s.goal is not None and s.type not in ("bar", "column", "line", "area", "progress"):
        raise UserError(f"goal is not shown by type {s.type!r}", "bar, column, line, area and progress have one")
    from ..render.charts import data_of, find

    d = data_of(s)
    if s.highlight not in (None, "") and find(d, s.highlight) is None and find(d, s.highlight, "cols") is None:
        raise UserError(f"Nothing in the data is called {s.highlight!r}", f"Rows: {', '.join(d.names[:12])}{' ...' if len(d.names) > 12 else ''}. Columns: {', '.join(d.cols)}. Or max, min, first, last, or a number")
    if isinstance(s.good, dict) and (bad := [k for k in s.good if k not in s.columns]):
        raise UserError(f"good: no column {bad[0]!r}", f"Columns: {', '.join(s.columns[1:])}")
    for k, v in s.format.items():
        if isinstance(v, dict):
            if k not in s.columns:
                raise UserError(f"format: no column {k!r}", f"Columns: {', '.join(s.columns[1:])}")
            if bad := [q for q in v if q not in FORMS]:
                raise UserError(f"format knows {', '.join(FORMS)}, not {bad[0]!r}")
        elif k not in FORMS:
            raise UserError(f"format: {k!r} is neither a column nor one of {', '.join(FORMS)}", '{"money":"RON"} for all, {"revenue":{"money":"EUR","decimals":2}} for one column')
    for f in [s.format, *(v for v in s.format.values() if isinstance(v, dict))]:
        if f.get("money"):
            locale.currency(str(f["money"]))


def facts(ed: Ed, c: Clip) -> dict[str, Any]:
    """How the chart comes out on this canvas, measured from its layout."""
    from ..core.anim import EvalCtx
    from ..render.charts import data_of, place_of, plan

    assert c.chart
    s = c.chart
    W, H = ed.seq.width, ed.seq.height
    u = min(W, H) / 1080
    w, room = place_of(c.size, W, H, EvalCtx(dur=c.duration, w=W, h=H))
    p = plan(s, w, room, u)
    d = data_of(s)
    sample = max((v for v in d.column(0) if v is not None), key=abs, default=None) if d.cols else None
    return {"size": f"{p.w:.0f}x{p.h:.0f}", "text_px": round(p.text / u), "rows": len(s.rows), "numbers_like": d.say(sample), **({"notes": p.notes} if p.notes else {})}


def _new_values(s: ChartSpec, given: dict[str, Any]) -> ChartSpec:
    d = s.model_dump(mode="json")
    if "format" in given:  # one kind of number replaces another
        f = given["format"]
        if not isinstance(f, dict):
            raise UserError('format is an object: {"money":"RON"}, {"percent":true}, {"unit":"km","decimals":1}')
        old = {k: v for k, v in d["format"].items() if not (k in ("money", "percent", "unit") and any(q in f for q in ("money", "percent", "unit")))}
        given = {**given, "format": {**old, **f} if f else {}}
    return ChartSpec.model_validate({**d, **given})


@op("charts")
def chart(
    ed: Ed, type: Kind | None = None, data: Any = None, clip: str | list[str] | None = None, at: Any = None, duration: Any = None, title: str | None = None, note: str | None = None, source: str | None = None,  # noqa: A002
    label: str | None = None, values: str | list[str] | None = None, last: int | None = None, decimal: str | None = None, lang: str | None = None, format: dict[str, Any] | None = None, highlight: str | int | None = None,  # noqa: A002
    goal: float | None = None, sort: Literal["none", "desc", "asc"] | None = None, top: int | None = None, stacked: bool | None = None, versus: str | None = None, previous: float | None = None, good: Literal["up", "down", "none"] | dict[str, Literal["up", "down", "none"]] | None = None,
    colors: list[str] | None = None, theme: Literal["dark", "light"] | None = None, panel: str | bool | None = None, font: str | None = None, position: str | None = None, size: list[Any] | None = None, track: str | None = None, name: str | None = None, **more: Any,
) -> dict[str, Any]:  # fmt: skip
    """Add a chart, or change one: clip=<id> with only what is new. It is one clip that keeps its data and draws itself, so its bars always
    match its numbers. type: bar (ranking, long names), column (few steps, time), line, area (time), donut (up to 6 parts of a whole),
    progress (towards goal; ring=true), number (big figure with its change against the row before; one per column), table, race (columns
    compete, rows are the moments). data: a .csv or .json path (label="week", values=["orders"], last=8 pick columns and the newest rows; op update_charts reads
    it again), {"Mon":12,"Tue":15}, or rows with a header [["week","orders"],["w1",12]]. Numbers may be written 1.299,50 lei, €1,299.50 or 12%.
    lang writes numbers and dates: ro 1.299,50, en 1,299.50. format: {"money":"RON"}, {"percent":true}, {"unit":"km","decimals":1}, or per column.
    highlight: a name, max, min, last: the others go grey. goal: a target line. sort, top=5, stacked. number: versus="vs last week", good="up" (or {"orders":"up","returns":"down"}).
    Colours and fonts come from the brand kit. Over footage it gets a card (panel="#112233", or false for none). position: center, top,
    bottom, left, right ...; size [w, h] in px or "80%", its height being the most it may take. More: intro (seconds it draws itself), base (line only:
    where the axis starts), compact, goal_label, words, text_scale."""
    given: dict[str, Any] = {k: v for k, v in {
        "type": type, "title": title, "note": note, "source": source, "format": format, "highlight": highlight, "goal": goal, "sort": sort, "top": top, "stacked": stacked, "versus": versus,
        "previous": previous, "good": good, "colors": colors, "theme": theme, "font": font,
    }.items() if v is not None}  # fmt: skip
    if lang is not None:
        given["lang"] = locale.language(lang)
    if given.get("highlight") == "":
        given["highlight"] = None
    own = {k: more.pop(k) for k in list(more) if k in ChartSpec.model_fields and k not in ("rows", "columns", "formats", "file", "ground")}
    given |= own
    for q in given.get("colors") or []:
        parse_color(q)
    if isinstance(panel, str):
        parse_color(panel)
    picks = {"label": label, "values": values, "last": last, "decimal": decimal}
    if clip is not None:
        if position is not None:
            raise UserError("position places a new chart", "Move this one with x and y, or size=[w, h]")
        return _change(ed, clip, data, given, picks, panel, size, at, duration, name, more)
    if type is None or data is None:
        raise UserError("A new chart needs type and data", f"{', '.join(Kind.__args__)}; {cd.SHAPES}")
    words = " ".join(str(q) for q in (title, note, source, data if not isinstance(data, str) else "") if q)
    if isinstance(data, str) and Path(data).expanduser().is_file():
        words += " " + cd.read_text(Path(data).expanduser())[:4000]
    given.setdefault("lang", spoken_here(ed, words))
    t = cd.table(data, label, values, last, decimal, given["lang"], type == "table")
    s = ChartSpec.model_validate(given)
    cd.fill(s, t)
    if isinstance(data, (str, Path)):
        p = Path(data).expanduser().resolve()
        s.file = {"path": str(p), "stamp": cd.stamp(p), "lang": s.lang, **{k: v for k, v in picks.items() if v is not None}}
    brand, body, head = brand_look(ed.doc)
    if not s.colors:
        s.colors = brand
    if font is None and body:
        s.font, s.head_font = body, head if head != body else None
    check_spec(s)
    t0 = ed.time(at) if at is not None else 0.0
    dur = ed.length(duration, t0) if duration is not None else 10.0 if s.type == "race" else 6.0
    ground, calm = _behind(ed, t0 + dur / 2)
    if theme is None:
        s.theme = "light" if calm and luminance(ground) > 0.4 and panel in (None, False) else "dark"
    if panel is None:
        s.panel = None if calm else CARD[s.theme]
    else:
        s.panel = (CARD[s.theme] if panel is True else panel) or None
    if isinstance(panel, str) and theme is None:
        s.theme = "light" if luminance(panel) > 0.4 else "dark"
    s.ground = ground if not s.panel else None
    given_place = {k: more[k] for k in ("x", "y", "anchor") if k in more}
    place = _place(position or "center", ed.seq.width / ed.seq.height, size)
    from .fields import expand_short, tidy

    f = expand_short(more, "chart")
    tf = {**place.pop("transform"), **f.pop("transform", {})}
    del given_place
    if s.panel and "anim_out" not in f:
        f["anim_out"] = {"type": "fade", "duration": 0.25}
    start = snap(t0, ed.fps)
    c = Clip.model_validate({"kind": "chart", "name": name or title or f"{s.type} chart", "start": start, "duration": max(1 / ed.fps, round(snap(t0 + dur, ed.fps) - start, 6)), "chart": s.model_dump(mode="json"), **place, **tidy({**f, "transform": tf}, ed.fps, dur)})
    if track:
        tr = ed.track(track)
    else:
        used = [i for i, q in enumerate(ed.seq.tracks) if q.type == "video" and any(k.start < c.end and k.end > c.start and k.kind != "captions" for k in q.clips)]
        tr = tl.free_track(ed.seq, c.start, c.end, "chart", max(used) + 1 if used else 0)
    ed.tie(c, "start", at)
    ed.tie(c, "end", duration)
    ed.put(tr, c, "error")
    ed.touched.append(c.id)
    for q in t.notes:
        ed.warn(q)
    _tell(ed, c)
    return {"clip": c.id, "track": tr.id, "start": c.start, "end": round(c.end, 3), "lang": s.lang, **facts(ed, c)}


def _place(position: str, ratio: float, size: list[Any] | None) -> dict[str, Any]:
    """Shares of the canvas, so that the chart keeps its place in every shape."""
    from ..render.charts import room_for

    if position not in POSITIONS:
        raise UserError(f"Unknown position {position!r}", f"Positions: {', '.join(POSITIONS)}")
    px, py = POSITIONS[position]
    third = position.endswith("_third")
    lo, hi = (0.08, 0.82) if ratio < 0.7 else (0.06, 0.94)  # below 82 % of a vertical video lie the app's own buttons
    if size is None:
        w, h = room_for(ratio, 1.0)
        if px != 0.5:
            w = "44%"
        if third or py != 0.5:
            h = "40%" if ratio < 0.7 else "44%"
        size = [w, h]
    y = py if third else lo + py * (hi - lo)
    return {"size": size, "transform": {"x": "50%" if px == 0.5 else f"{6 + px * 88:g}%", "y": "50%" if py == 0.5 else f"{y * 100:g}%", "anchor": [px, 0.5 if third else py]}}


def _tell(ed: Ed, c: Clip) -> None:
    s = c.chart
    assert s
    many = len(s.columns) - 1 if s.type != "donut" else len(s.rows)
    if s.type in ("table", "number", "progress"):
        many = 1
    if (hit := clash(s.colors[:many])) and s.highlight in (None, ""):
        ed.warn(f"Colours {s.colors[hit[0]]} and {s.colors[hit[1]]} are hard to tell apart, for colour-blind viewers above all; leave colors to the brand's first one")
    ground = s.panel or s.ground
    if ground and s.colors and contrast(s.colors[0], ground) < 1.6:
        ed.warn(f"{s.colors[0]} hardly shows on {ground[:7]}; it is drawn lighter or darker")
    parts = [v for r in s.rows for v in r[1:2] if isinstance(v, (int, float)) and v]
    if s.format.get("percent") and parts and all(abs(v) <= 1 for v in parts):
        ed.warn(f"{parts[0]:g} is shown as {parts[0]:g} %; for {parts[0] * 100:g} % the data must say {parts[0] * 100:g}")
    if c.duration < 2 and s.type != "number":
        ed.warn(f"The chart is on screen for {c.duration:.1f} s; it takes about 3 s to read one")


def _earlier(was: ChartSpec, now: ChartSpec) -> str | None:
    """``previous`` belongs to the figure it was given for. With a new one, the figure shown until now is the one before. Returns what to say about it."""
    old, new = (next((r[1] for r in reversed(q.rows) if len(r) > 1), None) for q in (was, now))
    if now.type != "number" or now.previous is None or old == new:
        return None
    gone = now.previous
    now.previous = None if len(now.rows) > 1 else old
    if now.previous is None:
        return f"previous={gone:g} belonged to the earlier numbers and is gone: the change is measured against the row before the last. previous=... sets another one"
    return f"the change is now measured against {old:g}, the figure shown until now, and no longer against {gone:g}. previous=... sets another one"


def _change(ed: Ed, ref: str | list[str], data: Any, given: dict[str, Any], picks: dict[str, Any], panel: str | bool | None, size: list[Any] | None, at: Any, duration: Any, name: str | None, more: dict[str, Any]) -> dict[str, Any]:
    from . import clips as cl

    out = []
    for _, c in ed.select(ref):
        if not c.chart:
            raise UserError(f"{c.id} is a {c.kind} clip, not a chart", "Select charts with clip=\"kind:chart\"")
        was = c.chart
        s = _new_values(was, given)
        if data is not None or any(v is not None for v in picks.values()):
            f = {} if data is not None else dict(was.file or {})
            if data is None and not f:
                raise UserError("label, values and last choose from a file or from new data", "This chart got its rows in a call: give data=... as well")
            pick = {**{k: f.get(k) for k in picks}, **{k: v for k, v in picks.items() if v is not None}}
            src = data if data is not None else f["path"]
            if data is not None and was.columns and pick["values"] is None and isinstance(src, (dict, list)) and (same := _same_shape(src, was)) is not src:
                src, pick = same, {**pick, "label": was.columns[0], "values": was.columns[1:]}
            t = cd.table(src, pick["label"], pick["values"], pick["last"], pick["decimal"], s.lang, s.type == "table")
            cd.fill(s, t)
            for q in t.notes:
                ed.warn(q)
            if "previous" not in given and (said := _earlier(was, s)):
                ed.warn(said)
            s.file = None
            if isinstance(src, (str, Path)):
                p = Path(src).expanduser().resolve()
                s.file = {"path": str(p), "stamp": cd.stamp(p), "lang": s.lang, **{k: v for k, v in pick.items() if v is not None}}
        if panel is not None:
            s.panel = (CARD[s.theme] if panel is True else panel) or None
        check_spec(s)
        c.chart = s
        if size is not None:
            c.size = size
        if name:
            c.name = name
        ed.touched.append(c.id)
        rest = {**more, **({"start": at} if at is not None else {}), **({"duration": duration} if duration is not None else {})}
        if rest:
            cl.set(ed, c.id, rest)
            c = ed.find(c.id)[1]
            assert c.chart
        _tell(ed, c)
        moved = cd.changes(was, s)
        out.append({"clip": c.id, **({"numbers": moved[:12] + ([f"and {len(moved) - 12} more"] if len(moved) > 12 else [])} if moved else {}), "set": [k for k in given] + (["data"] if data is not None else []), **facts(ed, c)})
    return out[0] if len(out) == 1 else {"charts": out}


def _same_shape(src: Any, was: ChartSpec) -> Any:
    """Plain values for a chart that has names already: [12, 15, 9] or "12; 15; 9" go to its rows in order."""
    if isinstance(src, list) and src and not any(isinstance(q, (list, dict)) for q in src) and len(was.columns) == 2 and not any(isinstance(q, str) and "=" in q for q in src):
        if len(src) != len(was.rows):
            raise UserError(f"{len(src)} values for {len(was.rows)} rows", f"Rows: {', '.join(str(r[0]) for r in was.rows)}. With other rows give names too: {{\"Mon\": 12, ...}}")
        return {"columns": list(was.columns), "rows": [[r[0], v] for r, v in zip(was.rows, src)]}
    if isinstance(src, dict) and len(was.columns) == 2 and not any(isinstance(q, (list, dict)) for q in src.values()):
        return {"columns": list(was.columns), "rows": [[k, v] for k, v in src.items()]}
    return src


def refill(s: ChartSpec, v: Any, folder: Path | None = None, notes: list[str] | None = None) -> ChartSpec:
    """New numbers for a saved chart: what a cell of a table or a call gives. A path, rows, names with values, or plain values in the order of the rows.
    notes: gets what there is to say about how they were read."""
    out = s.model_copy(deep=True)
    pick: dict[str, Any] = {}
    if isinstance(v, str):
        t = v.strip()
        p = Path(t).expanduser()
        p = folder / p if folder and not p.is_absolute() else p
        if t[:1] in "[{":
            import json

            v = json.loads(t)
        elif p.suffix.lower() in (".csv", ".json", ".tsv", ".txt"):
            v = p
            pick = {k: (s.file or {}).get(k) for k in ("label", "values", "last", "decimal")}
        elif "=" in t:
            v = dict(q.rsplit("=", 1) for q in re.split(r"[;|\n]", t) if q.strip())
        else:
            v = [q.strip() for q in re.split(r"[;|\n]", t)]
    elif isinstance(v, (int, float)):
        v = [v]
    if isinstance(v, list) and len(v) == 1 and not isinstance(v[0], (list, dict)) and s.type == "number":  # one new figure: what was current becomes the one before
        v = [*[r[1] for r in s.rows[1:]], v[0]] if len(s.rows) > 1 else v
    if not isinstance(v, Path):
        v = _same_shape(v, s)
        if isinstance(v, dict) and v.get("columns") == s.columns:
            pick = {"label": s.columns[0], "values": s.columns[1:]}
    t2 = cd.table(v, pick.get("label"), pick.get("values"), pick.get("last"), pick.get("decimal"), s.lang, s.type == "table")
    if not isinstance(v, Path):  # numbers given bare keep the money or percent they had
        says = lambda c: t2.formats.get(c, {})  # noqa: E731
        t2.formats = {c: {**({} if {"money", "percent", "unit"} & says(c).keys() else {k: q for k, q in s.formats.get(c, {}).items() if k != "decimals"}), **says(c)} for c in t2.columns[1:]}
    cd.fill(out, t2)
    out.file = {"path": str(v.resolve()), "stamp": cd.stamp(v), "lang": s.lang, **{k: q for k, q in pick.items() if q is not None}} if isinstance(v, Path) else None
    said = _earlier(s, out)
    if notes is not None:
        notes += [*t2.notes, *([said] if said else [])]
    check_spec(out)
    return out


@op("charts")
def update_charts(ed: Ed, clip: str | list[str] | None = None, file: str | None = None) -> dict[str, Any]:
    """Read the .csv or .json files of the charts again and show the new numbers. Every sequence of the project is done at once (other shapes, other
    languages). clip: only these charts of this sequence. file: read this one instead, for example next week's export with the same columns.
    The reply lists each number that changed."""
    todo = [(ed.seq, c) for _, c in ed.select(clip)] if clip is not None else [(s, c) for s in ed.doc.sequences.values() for t in s.tracks for c in t.clips if c.chart and c.chart.file]
    todo = [(s, c) for s, c in todo if c.chart]
    if not todo or not any(c.chart and c.chart.file for _, c in todo):
        raise UserError("No chart here was made from a file", 'New numbers in a call: {"op":"chart","clip":"<id>","data":{...}}')
    out: list[dict[str, Any]] = []
    same = 0
    for s, c in todo:
        spec = c.chart
        assert spec
        if not spec.file:
            continue
        new = spec.model_copy(deep=True)
        if file is not None:
            new.file = {**spec.file, "path": str(Path(file).expanduser().resolve())}
        t, stamp = cd.reread(new)
        cd.fill(new, t)
        said = _earlier(spec, new)
        assert new.file
        new.file["stamp"] = stamp
        try:
            check_spec(new)
        except UserError as e:
            raise UserError(f"Chart {c.name or c.id} in {s.id}: {e.message}", e.hint) from None
        moved = cd.changes(spec, new)
        c.chart = new
        if not moved:
            same += 1
            continue
        ed.touched.append(c.id)
        for q in [*t.notes, *([said] if said else [])]:
            ed.warn(q)
        fact = facts(Ed(ed.doc, s), c)
        out.append({"clip": c.id, "sequence": s.id, "name": c.name, "numbers": moved[:12] + ([f"and {len(moved) - 12} more"] if len(moved) > 12 else []), **({"notes": fact["notes"]} if fact.get("notes") else {})})
    return {"updated": out, **({"unchanged": same} if same else {})}


def review(doc: Project, seq: Sequence, add: Any) -> None:
    """What op check says about charts: numbers that moved on without them, and what has no room."""
    for t in seq.tracks:
        for c in t.clips:
            if not c.chart or not c.enabled or t.hidden:
                continue
            who = f'Chart "{c.chart.title or c.name}"'
            if why := cd.stale(c.chart):
                add("warning", f"{who}: {why}", c.start, c.id, "op update_charts")
            for q in facts(Ed(doc, seq), c).get("notes", []):
                add("info" if q.startswith("the axis starts") else "warning", f"{who}: {q}", c.start, c.id)
            still = c.duration - min(c.chart.intro, 0.6 * c.duration)
            if c.chart.type != "race" and still < 1:
                add("info", f"{who} stands complete for only {still:.1f} s: too short to read", c.start, c.id, "make it longer, or intro shorter")


# --------------------------------------------------------------------------- the older chart titles

TITLES = ("bar_chart", "line_chart", "comparison_bars")


def from_title(ed: Ed, template: str, at: Any, duration: Any, text: Any, colors: list[str] | None, position: Any, params: dict[str, Any]) -> dict[str, Any]:
    """The chart titles of the catalogue as a chart that keeps its numbers."""
    from ..core.locale import read_numbers
    from ..library.titles import TEMPLATES, _fields, _fonts, _misfit, _palette
    from ..library.titles import pair as pair_of

    t = TEMPLATES[template]
    f = _fields(t, text)
    given = [str(q) for q in f["values"]] if template == "line_chart" else [pair_of(q)[1] for q in f["items"]] if isinstance(f["items"], list) else []
    for q in given:  # a chart never draws something else in place of a number it could not read
        if not q.strip() or not read_numbers([q]):
            raise _misfit(t, f, UserError(f"{q!r} is not a number"))
    pal, (head, body) = _palette(t, ed.doc, colors), _fonts(t, ed.doc, params)
    common = {"title": f.get("title") or "", "colors": [pal[0]], "panel": pal[2] + "F2" if len(pal[2]) == 7 else pal[2], "font": body, "head_font": head, "at": at, "duration": duration if duration is not None else t.dur}
    if isinstance(position, str):
        common["position"] = position
    elif position is not None:
        common |= {"x": position[0], "y": position[1]} if any(abs(float(q)) > 1.5 for q in position if isinstance(q, (int, float))) else {"x": f"{float(position[0]) * 100:g}%", "y": f"{float(position[1]) * 100:g}%"}
    pairs = lambda v: [[str(k), q] for k, q in v.items()] if isinstance(v, dict) else [[p.strip() for p in (list(q) if isinstance(q, (list, tuple)) else str(q).rsplit("=", 1))] for q in v]  # noqa: E731
    if template == "line_chart":
        vals = list(f["values"])
        names = [str(i + 1) for i in range(len(vals))]
        names[0], names[-1] = f.get("first") or names[0], f.get("last") or names[-1]
        r = chart(ed, "line", [["name", "value"], *[[a, b] for a, b in zip(names, vals)]], format={"unit": f["unit"].strip()} if f.get("unit") else None, words={n: "" for n in names[1:-1]}, **common)
    else:
        rows = pairs(f["items"])
        unit = str(f.get("unit") or "").strip()
        best = {"last": len(rows) - 1, "first": 0, "high": "max", "low": "min"}.get(str(params.get("best", "last")), len(rows) - 1) if template == "comparison_bars" else "max"
        r = chart(ed, "bar", [["name", "value"], *rows], format={"percent": True} if unit == "%" else {"unit": unit} if unit else None, highlight=best, source=f.get("source") or None, **common)
    return {**r, "note": f"{template} is a chart that keeps its data: change it with op chart(clip, data=...)"}
