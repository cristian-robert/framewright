"""Every title template must build valid, readable, settled clips on every canvas shape."""

from __future__ import annotations

import json
from typing import Any

import pytest

from framewright.core import anim
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import Clip, Project, Sequence, Track
from framewright.library import titles
from framewright.library.animations import LOOPS, MOVES, TEXT
from framewright.library.titles import TEMPLATES, build, listing
from framewright.ops.fields import tidy
from framewright.render.compositor import BLEND
from framewright.render.text import current_text, layout_text

SIZES = {"16x9": (1920, 1080), "9x16": (1080, 1920), "1x1": (1080, 1080), "4x5": (1080, 1350)}
CATEGORIES = {"lower_third", "big_title", "opener", "quote", "list", "data", "callout", "social", "cta", "badge", "hook", "film"}
BLEEDS = {"credits_roll", "hook_tape", "hook_question", "seal", "emblem", "ribbon", "phone_toast"}  # meant to leave the frame, or set on a curve
PACED = {"countdown", "credits_roll", "chat", "rec", "live"}  # the content runs over the whole length


def project(size: str = "16x9", **kw: Any) -> tuple[Project, Sequence]:
    w, h = SIZES[size]
    s = Sequence(id="s", width=w, height=h, fps=30)
    return Project(id="p", name="p", active="s", sequences={"s": s}, **kw), s


def clips_of(template: str, size: str = "16x9", text: Any = None, **kw: Any) -> tuple[list[Clip], list[int], dict[str, Any]]:
    d, s = project(size)
    raw, info = build(template, d, s, text, **kw)
    layers = [c.pop("layer") for c in raw]
    return [Clip.model_validate(tidy(c, 30, c["duration"])) for c in raw], layers, info


def boxes(clips: list[Clip], size: str) -> list[tuple[str, float, float, float, float]]:
    """Where each text rests in the middle of the title."""
    w, h = SIZES[size]
    out = []
    for c in clips:
        if c.kind != "text" or not c.text:
            continue
        ctx = EvalCtx(t=c.duration * 0.55, dur=c.duration, w=w, h=h)
        lay = layout_text(c.text, ctx, current_text(c.text, ctx))
        x, y = anim.num(c.transform.x, ctx, w), anim.num(c.transform.y, ctx, h)
        ax, ay = anim.vec2(c.transform.anchor, ctx)
        out.append((c.name or "", x - ax * lay.w, y - ay * lay.h, x + (1 - ax) * lay.w, y + (1 - ay) * lay.h))
    return out


def inside(clips: list[Clip], size: str, slack: float = 0.03) -> None:
    w, h = SIZES[size]
    m = slack * min(w, h)  # line boxes are taller than the letters in them
    for name, x0, y0, x1, y1 in boxes(clips, size):
        assert x0 >= -m and x1 <= w + m and y0 >= -m and y1 <= h + m, f"{name} leaves the frame: {x0:.0f},{y0:.0f} to {x1:.0f},{y1:.0f}"


def test_listing() -> None:
    items = listing()
    assert len(items) >= 70
    assert len({x["id"] for x in items}) == len(items)
    assert {x["category"] for x in items} == CATEGORIES
    for x in items:
        assert {"id", "name", "category", "desc", "tags", "fields", "duration"} <= set(x)
        assert x["desc"] and x["fields"] and x["duration"] > 0
    json.dumps(items)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("template", TEMPLATES)
def test_template(template: str, size: str) -> None:
    clips, layers, info = clips_of(template, size)
    dur = info["duration"]
    assert info["group"].startswith("g_") and dur == TEMPLATES[template].dur
    assert 1 <= len(clips) <= 24
    for c, lay in zip(clips, layers, strict=True):
        assert c.start >= 0 and c.end <= dur + 1e-6 and lay >= 0
        assert c.blend in BLEND
        # Nothing may depend on an explicit null: projects are saved without them
        assert Clip.model_validate_json(c.model_dump_json(exclude_none=True)) == c
        for a in (c.anim_in, c.anim_out):
            assert a is None or a.type in MOVES or a.type in TEXT
        assert c.anim_loop is None or c.anim_loop.type in LOOPS
    # Clips that share time need their own layer, stacked in drawing order
    for i, a in enumerate(clips):
        for j in range(i):
            b = clips[j]
            if a.start < b.end - 1e-6 and b.start < a.end - 1e-6:
                assert layers[i] > layers[j]
    if template not in BLEEDS:
        inside(clips, size)
    if template not in PACED:
        for c in clips:
            if c.anim_in:
                assert c.start + c.anim_in.delay + c.anim_in.duration <= dur * 0.41 + 0.02
            if c.anim_out:
                assert c.anim_out.delay + c.anim_out.duration <= dur * 0.25


@pytest.mark.parametrize("size", ["16x9", "9x16"])
@pytest.mark.parametrize("template", [t for t in TEMPLATES if t not in BLEEDS])
def test_long_text_stays_in_frame(template: str, size: str) -> None:
    t = TEMPLATES[template]
    numeric = {"value", "score", "count", "viewers", "number", "from", "year", "new", "old", "rating", "ratio", "start", "values", "highlight", "emphasis", "icon"}

    def longer(v: Any) -> Any:
        if isinstance(v, list):
            return [longer(x) for x in v]
        a, sep, b = str(v).partition("=")
        return f"{a} with a good many more words than planned{sep}{b}"

    clips, _, _ = clips_of(template, size, {k: v if k in numeric else longer(v) for k, v in t.fields.items() if v})
    inside(clips, size)


def test_text_forms() -> None:
    def texts(*a: Any, **k: Any) -> list[str]:
        return [c.text.text for c in clips_of(*a, **k)[0] if c.text]

    assert set(texts("lt_clean", text="Ana Pop | Pilot")) == {"Ana Pop", "Pilot"}
    assert texts("lt_clean", text="Ana Pop") == ["Ana Pop"]  # sample text never leaks into a real title
    assert set(texts("lt_clean", text={"role": "Pilot", "name": "Ana Pop"})) == {"Ana Pop", "Pilot"}
    assert {"Trip", "Maps", "Water"} <= set(texts("bullets", text="Trip|Maps|Water"))
    assert {"Trip", "Maps"} <= set(texts("bullets", text={"title": "Trip", "items": ["Maps"]}))
    assert "Subscribed" in texts("subscribe", text="Join")  # labels the template needs keep their default


def test_errors_name_the_choices() -> None:
    d, s = project()
    with pytest.raises(UserError, match="No title template") as e:
        build("lower third fancy", d, s)
    assert "lt_clean" in (e.value.hint or "")
    with pytest.raises(UserError, match="no field 'job'") as e:
        build("lt_clean", d, s, {"name": "A", "job": "B"})
    assert "role" in (e.value.hint or "")
    for bad in ({"text": {"role": "x"}}, {"text": "a|b|c|d"}, {"position": "middle-ish"}, {"params": {"speed": 2}}, {"colors": ["nope"]}, {"duration": 0.1}, {"scale": 9}):
        with pytest.raises(UserError):
            build("lt_clean", d, s, **bad)
    with pytest.raises(UserError, match="needs 'items'"):
        build("bullets", d, s, "Only a heading")
    with pytest.raises(UserError, match="no number"):
        build("counter", d, s, "many")


def test_colors_and_brand() -> None:
    bar = next(c for c in clips_of("lt_clean", colors=["#00FF88"])[0] if c.name == "Bar")
    assert bar.shape and bar.shape.fill == "#00FF88"
    d, s = project(brand={"colors": ["#123456", "#ABCDEF"], "fonts": {"heading": "Sora", "body": "Nunito"}})
    raw, _ = build("lt_clean", d, s)
    by = {c["name"]: c for c in raw}
    assert by["Bar"]["shape"]["fill"] == "#123456"
    assert by["Name"]["text"]["font"] == "Sora" and by["Role"]["text"]["font"] == "Nunito"
    raw, _ = build("neon_sign", d, s)  # here the face is the idea
    assert next(c for c in raw if c["name"] == "Sign")["text"]["font"] == "Pacifico"
    raw, _ = build("lt_clean", d, s, colors=["#FF0000"], params={"font": "Anton"})
    by = {c["name"]: c for c in raw}
    assert by["Bar"]["shape"]["fill"] == "#FF0000" and by["Name"]["text"]["font"] == "Anton"


def test_position_and_scale() -> None:
    def name(**k: Any) -> tuple[float, float, float, float]:
        clips = clips_of("lt_clean", **k)[0]
        return next(b[1:] for b in boxes(clips, "16x9") if b[0] == "Name")

    base, top, small = name(), name(position="top_right"), name(scale=0.6)
    assert top[0] > 960 and top[3] < 300 and base[2] < 960 and base[1] > 540
    assert (small[2] - small[0]) == pytest.approx((base[2] - base[0]) * 0.6, rel=0.03)
    at = clips_of("focus_box", position=[0.25, 0.4])[0][0]  # callouts aim at the position
    assert (at.transform.x, at.transform.y) == (pytest.approx(480), pytest.approx(432))


@pytest.mark.parametrize("template", ["lt_boxed", "checklist", "counter", "subscribe", "split_flap"])
def test_short_titles_still_settle(template: str) -> None:
    clips, _, info = clips_of(template, duration=1.2)
    assert info["duration"] == 1.2
    for c in clips:
        if c.anim_in:
            assert c.anim_in.delay + c.anim_in.duration <= 1.2 * 0.41 + 0.02


def test_number_parsing() -> None:
    n = titles.number("$1,250.50")
    assert (n.v, n.prefix, n.decimals, n.sep) == (1250.5, "$", 2, ",")
    n = titles.number("72%")
    assert (n.v, n.suffix, n.decimals, n.sep) == (72, "%", 0, "")
    assert titles.number("2024").sep == ""
    assert titles.number("48,200").v == 48200


def test_title_op() -> None:
    from framewright.ops.registry import Ed, run_op

    d, s = project()
    s.tracks = [Track(id="v1", clips=[Clip(id="c_bg", kind="solid", color="#224466", start=0, duration=20)])]
    r = run_op(Ed(d, s), {"op": "title", "template": "countdown", "at": 2, "duration": 3, "text": "3"})
    made = [(i, c) for i, t in enumerate(s.tracks) for c in t.clips if c.id in r["clips"]]
    assert len(made) == len(r["clips"]) and {c.group for _, c in made} == {r["group"]}
    assert min(i for i, _ in made) >= 1 and min(c.start for _, c in made) == 2
    assert max(c.end for _, c in made) == pytest.approx(5)
    assert len(s.tracks) <= 5  # the numbers follow each other on one track


def test_pixel_and_fraction_positions_agree():
    from framewright.core.model import Project, Sequence
    from framewright.library.titles import build

    seq = Sequence(id="main", width=1080, height=1920)
    doc = Project(id="p", name="p", sequences={"main": seq})
    a, _ = build("hook_box", doc, seq, "Hello there", 2, position=[540, 1152])
    b, _ = build("hook_box", doc, seq, "Hello there", 2, position=[0.5, 0.6])
    assert a == b
    c, _ = build("arrow_label", doc, seq, "Here", 2, params={"target": [540, 1152]})
    d, _ = build("arrow_label", doc, seq, "Here", 2, params={"target": [0.5, 0.6]})
    assert c == d
    with pytest.raises(UserError):
        build("hook_box", doc, seq, "Hello", 2, position=[5000, 100])
