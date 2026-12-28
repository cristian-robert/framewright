"""Slides of text for films and carousels: one call for one slide or a whole set, fitted by themselves."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from ..core import timeline as tl
from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import Clip, SlideSpec
from ..core.spoken import is_word
from ..core.timecode import snap
from ..library.chart_colors import luminance
from .registry import Ed, op

FIELDS = ("layout", "heading", "kicker", "text", "number", "author", "items", "columns", "numbered", "page", "align")
PER_SLIDE = (*FIELDS, "duration", "reveal", "name", "text_scale", "ground", "theme", "colors", "intro")


def _layout(d: dict[str, Any]) -> str:
    """The form that the given fields ask for."""
    if d.get("columns"):
        return "compare"
    if d.get("number") not in (None, ""):
        return "number"
    if items := d.get("items"):
        return "agenda" if all(isinstance(i, (list, tuple)) and len(i) == 2 and re.match(r"^\d{1,2}[:.]\d\d|^\d{1,2}\s*(am|pm|h)?$", str(i[0]).strip(), re.I) for i in items) else "points"
    if d.get("author"):
        return "quote"
    return "text" if len(str(d.get("text") or "")) > 90 or not d.get("heading") else "title"


def words_of(s: SlideSpec) -> int:
    flat = [s.heading, s.kicker, s.text, s.number, s.author, *(str(q) for i in s.items for q in (i if isinstance(i, (list, tuple)) else [i])), *(str(q) for c in s.columns for q in [c.get("heading", ""), *(c.get("items") or [])])]
    return len(" ".join(flat).split())


def reading(s: SlideSpec) -> float:
    """Seconds a slide needs: about three words a second, plus a moment to arrive."""
    return max(2.5, min(15.0, round(1.0 + words_of(s) / 3, 1)))


def _small(s: SlideSpec, W: float, H: float) -> bool:  # noqa: N803
    from ..render.slides import LEAST, plan

    u = min(W, H) / 1080
    return plan(s, W, H, u).text < LEAST * 0.86 * u - 0.01


def _parts(s: SlideSpec, W: float, H: float) -> list[SlideSpec]:  # noqa: N803
    """One slide, or several where the words would get too small on one."""
    if not _small(s, W, H):
        return [s]
    if s.layout in ("points", "agenda") and len(s.items) > 1:
        what, all_ = "items", list(s.items)
    elif s.layout == "text":
        what, all_ = "text", [p for p in re.split(r"\n+", s.text) if p.strip()]
        if len(all_) < 2:
            all_ = re.split(r"(?<=[.!?…])\s+", s.text.strip())
    elif s.layout == "quote":
        what, all_ = "text", re.split(r"(?<=[.!?…,;])\s+", s.text.strip())
    else:
        return [s]
    for n in range(2, min(len(all_), 12) + 1):
        size = math.ceil(len(all_) / n)
        cut = [all_[i : i + size] for i in range(0, len(all_), size)]
        sep = "\n" if what == "text" and s.layout == "text" and "\n" in s.text else " "
        got = [s.model_copy(update={what: p if what == "items" else sep.join(p), **({"author": ""} if what == "text" and i < len(cut) - 1 else {})}, deep=True) for i, p in enumerate(cut)]
        if not any(_small(g, W, H) for g in got) or n == min(len(all_), 12):
            return got
    return [s]


@op("text")
def slides(
    ed: Ed, slides: list[dict[str, Any]] | dict[str, Any] | None = None, at: Any = None, each: Any = None, pages: bool = False, theme: Literal["dark", "light"] | None = None, ground: str | bool | None = None, colors: list[str] | None = None,
    font: str | None = None, head_font: str | None = None, align: Literal["left", "center"] | None = None, reveal: Literal["together", "one_by_one"] = "together", split: bool = True, transition: str | None = None, clip: str | None = None, track: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Add slides of text for a film or a carousel: title, points, quote, big number, comparison, agenda, paragraph. Each fits its words to the canvas by
    itself, also after a resize, a translation or in a template; long lists and texts go on over a second slide (split=false: smaller instead). For a
    carousel export_still at the given still times. Each slide is an object, its layout follows from what you give:
    title {"heading","text","kicker"} | points {"heading","items":["...",["Title","detail"]],"numbered":true} | text {"heading","text"} |
    quote {"text","author"} | number {"number":"3 of 4","text"} | compare {"heading","columns":[{"heading":"Before","items":[...]},{"heading":"After",...}]} |
    agenda {"heading","items":[["09:00","Opening"]]}. *word* = in the main colour. Also per slide: layout, duration, reveal, page, ground, name.
    Without duration a slide stays as long as reading takes (each=4 for all). reveal="one_by_one": points appear in turn; a slide's own
    reveal=["@first",...] or seconds puts each point on its word. pages=true numbers them. ground: colour (over footage with alpha, "#000000B0"),
    false = none. at: default after the last clip of the main track. clip=<id>, slides={...} changes one slide."""
    from .charts import brand_look

    W, H = ed.seq.width, ed.seq.height
    if clip is not None:
        return _change(ed, clip, slides, {"theme": theme, "ground": ground, "colors": colors, "font": font, "head_font": head_font, "align": align})
    todo = [slides] if isinstance(slides, dict) else list(slides or [])
    if not todo:
        raise UserError("slides needs at least one slide", '[{"heading":"Why it works","items":["One","Two"]}]')
    brand, body, head = brand_look(ed.doc)
    if isinstance(ground, str):
        parse_color(ground)
    base: dict[str, Any] = {"colors": colors or brand[:1], "font": font or body or "Inter", "head_font": head_font or (head if head != (font or body) else None), "align": align or "left"}
    base["theme"] = theme or ("light" if isinstance(ground, str) and luminance(ground) > 0.4 else "dark")
    base["ground"] = None if ground is False else ground if isinstance(ground, str) else "#FFFFFF" if base["theme"] == "light" else "#101114"
    main = tl.append_track(ed.seq, "slide")
    t0 = ed.time(at) if at is not None else max((c.end for c in main.clips), default=0.0) if main and main.type == "video" else 0.0
    made: list[tuple[SlideSpec, dict[str, Any], str]] = []
    for n, d in enumerate(todo, 1):
        if not isinstance(d, dict):
            raise UserError(f"Slide {n} is not an object", 'Like {"heading":"...","items":[...]}')
        if bad := [k for k in d if k not in PER_SLIDE]:
            raise UserError(f"Slide {n} has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(PER_SLIDE)}")
        s = _spec({**base, **{k: v for k, v in d.items() if k in (*FIELDS, "text_scale", "ground", "theme", "colors", "intro") and v is not None}}, d, n)
        parts = _parts(s, W, H) if split else [s]
        if len(parts) > 1:
            ed.warn(f"Slide {n} ({(s.heading or s.text)[:40]!r}) goes on over {len(parts)} slides, so that its text stays readable")
        made += [(p, {**d, **({"reveal": None} if len(parts) > 1 else {})}, str(d.get("name") or s.heading or s.text or s.number)[:40].replace("*", "") + (f" {i}" if i > 1 else "")) for i, p in enumerate(parts, 1)]
    out: list[dict[str, Any]] = []
    t = t0
    tr = ed.track(track) if track else None
    lengths = []
    for s, d, _ in made:
        want = d.get("duration", each)
        dur = ed.length(want, t) if want is not None else reading(s)
        lengths.append((t, max(1 / ed.fps, round(snap(t + dur, ed.fps) - t, 6)), want))
        t = lengths[-1][0] + lengths[-1][1]
    if tr is None:
        tr = main if main and main.type == "video" and not main.locked and not tl.overlaps(main, t0, t) else tl.free_track(ed.seq, t0, t, "slide", 0 if main is None else ed.seq.tracks.index(main))
    for i, ((s, d, name), (a, dur, want)) in enumerate(zip(made, lengths)):
        if pages and not s.page:
            s.page = f"{i + 1}/{len(made)}"
        c = Clip.model_validate({"kind": "slide", "name": name, "start": a, "duration": dur, "slide": s.model_dump(mode="json")})
        _appear(ed, c, d.get("reveal", reveal if s.layout in ("points", "agenda", "compare", "text") else None))
        if i == 0:
            ed.tie(c, "start", at)
        if want is not None:
            ed.tie(c, "end", want)
        if transition and i:
            c.transition_in = {"type": transition, "duration": 0.4}  # type: ignore[assignment]
            c = Clip.model_validate(c.model_dump(mode="json"))
        ed.put(tr, c, "error")
        ed.touched.append(c.id)
        out.append({"clip": c.id, "layout": s.layout, "start": round(a, 3), "seconds": round(dur, 2), "still": round(a + dur - min(0.3, dur / 4), 2), **_facts(ed, c)})
    return {"slides": out, "track": tr.id, "end": round(t, 3)}


def _spec(d: dict[str, Any], given: dict[str, Any], n: int) -> SlideSpec:
    d = {**d, "layout": given.get("layout") or _layout(given)}
    for k in ("heading", "kicker", "text", "number", "author", "page"):
        if d.get(k) is not None:
            d[k] = str(d[k]).strip()
    s = SlideSpec.model_validate(d)
    need = {"points": s.items, "agenda": s.items, "compare": s.columns, "quote": s.text or s.heading, "number": s.number, "text": s.text or s.heading, "title": s.heading or s.text}[s.layout]
    if not need:
        raise UserError(f"Slide {n}: layout {s.layout!r} needs {({'points': 'items', 'agenda': 'items', 'compare': 'columns', 'quote': 'text', 'number': 'number', 'text': 'text', 'title': 'heading'})[s.layout]}")
    if s.layout == "compare" and not (2 <= len(s.columns) <= 3 and all(isinstance(c, dict) and set(c) <= {"heading", "items"} for c in s.columns)):
        raise UserError(f"Slide {n}: compare takes two or three columns", '"columns":[{"heading":"Before","items":["..."]},{"heading":"After","items":["..."]}]')
    if s.layout == "agenda" and not all(isinstance(i, (list, tuple)) and len(i) == 2 for i in s.items):
        raise UserError(f"Slide {n}: agenda items are pairs", '["09:00","Opening"]')
    for q in s.colors:
        parse_color(q)
    return s


def _appear(ed: Ed, c: Clip, how: Any) -> None:
    """When each item comes: in turn over the first two thirds, or at the given moments of the clip or spoken words."""
    s = c.slide
    assert s
    n = len(s.items) or len([p for p in re.split(r"\n+", s.text) if p.strip()])
    if how in (None, "together") or n < 1:
        s.reveal = []
    elif how == "one_by_one":
        s.reveal = [round(0.35 + i * max(0.35, 0.62 * c.duration / n), 3) for i in range(n)]
    elif isinstance(how, list):
        if len(how) != n:
            raise UserError(f"reveal gives {len(how)} moments for {n} items")
        s.reveal = [round(ed.local(v, c), 4) for v in how]
        for i, v in enumerate(how):
            if is_word(v):
                ed.tie(c, f"slide.reveal.{i}", v)
    else:
        raise UserError('reveal is "together", "one_by_one" or a list with one time or "@word" per item')


def _facts(ed: Ed, c: Clip) -> dict[str, Any]:
    from ..render.slides import plan

    assert c.slide
    u = min(ed.seq.width, ed.seq.height) / 1080
    p = plan(c.slide, ed.seq.width, ed.seq.height, u)
    need = reading(c.slide)
    notes = [*p.notes, *([f"{words_of(c.slide)} words need about {need:.0f} s to read, and it is on screen for {c.duration:.1f} s"] if c.duration < need * 0.6 else [])]
    return {"text_px": round(p.text / u), **({"notes": notes} if notes else {})}


def _change(ed: Ed, ref: str, given: Any, look: dict[str, Any]) -> dict[str, Any]:
    _, c = ed.find(ref)
    if not c.slide:
        raise UserError(f"{c.id} is a {c.kind} clip, not a slide")
    d = given[0] if isinstance(given, list) and len(given) == 1 else given or {}
    if not isinstance(d, dict):
        raise UserError("clip changes one slide", 'slides={"heading":"New words"}')
    if bad := [k for k in d if k not in PER_SLIDE]:
        raise UserError(f"A slide has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(PER_SLIDE)}")
    look = {k: v for k, v in look.items() if v is not None}
    if look.get("ground") is False:
        look["ground"] = None
    old = c.slide.model_dump(mode="json")
    new = {**old, **look, **{k: v for k, v in d.items() if k in SlideSpec.model_fields and k not in ("reveal", "layout")}}
    c.slide = _spec(new, {"layout": d.get("layout") or old["layout"]}, 1)
    if "reveal" in d:
        _appear(ed, c, d["reveal"])
    elif len(c.slide.items) != len(old["items"]) and c.slide.reveal:
        _appear(ed, c, "one_by_one")
    if d.get("name"):
        c.name = str(d["name"])
    ed.touched.append(c.id)
    if d.get("duration") is not None:
        from . import clips as cl

        cl.set(ed, c.id, {"duration": d["duration"]})
        c = ed.find(c.id)[1]
    return {"clip": c.id, **_facts(ed, c)}


def review(ed: Ed, add: Any) -> None:
    """What op check says about slides."""
    for t in ed.seq.tracks:
        for c in t.clips:
            if c.slide and c.enabled and not t.hidden:
                for q in _facts(ed, c).get("notes", []):
                    add("warning", f'Slide "{(c.slide.heading or c.slide.text or c.slide.number)[:40]}": {q}', c.start, c.id)
