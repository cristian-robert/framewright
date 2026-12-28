"""Titles whose words arrive while they are said: a white line with one serif word on a plate, one huge word, a number that rolls, a list that opens.

Every part of them is a clip of its own that is tied to its word, so all of it goes along when the voice changes. An entrance ends on the word,
never after it.
"""

from __future__ import annotations

import re
from typing import Any

from ..core.errors import UserError
from .titles import EXPO, QUINT, SWIPE, WHITE, Box, Kit, Node, fade, number, on, tpl

LEAD = 0.36  # seconds an entrance takes, so it starts this long before the word


def words_of(k: Kit, field: str, item: int = 0) -> list[int]:
    return [i for i, (f, n, _) in enumerate(k.units) if f == field and n == item]


def marks(k: Kit, n: Node, x0: float = -1e9, x1: float = 1e9) -> tuple[float, float]:
    """How far accents reach above the capitals and tails below the last baseline, between two places, design px. The comma of a Ț is as much a
    letter as the T."""
    lay = n.lay
    assert lay is not None
    up = down = 0.0
    first, last = min(c.y for c in lay.clusters), max(c.y for c in lay.clusters)
    for c in lay.clusters:
        a = n.ox + c.x / k.u
        if not c.text.strip() or c.font.color or a > x1 or a + c.adv / k.u < x0:
            continue
        for g in c.glyphs:
            if e := c.font.hbfont.get_glyph_extents(g[0]):
                s = c.size / c.font.upem / k.u
                if c.y == first:
                    up = max(up, e.y_bearing * s - n.cap)
                if c.y == last:
                    down = max(down, -(e.y_bearing + e.height) * s)
    return up, down


def each_word(k: Kit, whole: Node) -> list[tuple[int, str, float, float]]:
    """The words of a laid-out text: (which word, its letters, where its ink begins, its baseline), design px. A word that is broken over two lines
    ("într-|o") comes in two pieces. Words are what stands between spaces: a layout also breaks behind a hyphen and between Chinese characters."""
    lay, out = whole.lay, []
    assert lay is not None
    text = str(whole.d["text"]["text"])
    for i, m in enumerate(re.finditer(r"\S+", text)):
        mine = [c for c in lay.clusters if m.start() <= c.ci < m.end()]
        rows = sorted({c.line for c in mine})
        starts = [min(c.ci for c in mine if c.line == r) for r in rows]
        for r, a, b in zip(rows, starts, [*starts[1:], m.end()]):
            c = min((c for c in mine if c.line == r), key=lambda c: c.x)
            g = c.font.hbfont.get_glyph_extents(c.glyphs[0][0]) if c.glyphs and not c.font.color else None
            bear = g.x_bearing / c.font.upem * c.size if g else 0.0
            out.append((i, text[m.start() if r == rows[0] else a : b], whole.ox + (c.x + bear) / k.u, whole.oy + c.y / k.u))
    return out


def line_of_words(k: Kit, field: str, whole: Node, **style: Any) -> list[Node]:
    """One clip per word, where the word stands in the line, rising letter by letter until it is said."""
    k.drop(whole)
    out = []
    ids = words_of(k, field)
    for q, w, x, y in each_word(k, whole):
        n = k.text(w, x, y, whole.size, w=99999, name=f"Word {len(out) + 1}", **style)
        lead = n.said(ids[q], LEAD)
        d = min(0.26, lead)
        n.enter(0, d, QUINT, unit="char", st=(lead - d) / max(1, len(w) - 1), dy=whole.size * 0.62).leave(0, 0.2, "out_cubic", dy=whole.size * 0.22)
        out.append(n)
    return out


@tpl("plate", "Line and Plate", "big_title", "A bold white line rises word by word as it is said, and one serif word lands on a coloured plate", "talking head behind head person speaker short reel two lines serif plate word by word spoken",
     {"top": "only three", "low": "words"}, 3, ("#2E5BFF", WHITE, "#0B0C0F"), ("Inter", "Instrument Serif"), params={"shift": 0.1, "y": None, "size": 1.0}, about={"y": "baseline of the white line, 0..1 of the height; with behind=true it finds a free place by itself", "shift": "how far the plate stands beside the middle, share of the width, negative = left", "size": "1 = as drawn; smaller also makes the plate narrower"}, spoken=("top", "low"), keep=())  # fmt: skip
def _(k: Kit) -> None:
    s = k.safe
    top, low = k.f["top"], k.f["low"]
    wide = min(s.w * 1.06, k.dw - 80)
    z = k.by(170, 196, 180) * float(k.p["size"])
    cy = k.by(k.dh * 0.42, k.dh * 0.21, k.dh * 0.3) if k.p["y"] is None else k.dh * float(k.p["y"])  # baseline of the white line
    whole = k.text(top, k.dw / 2, cy, z, at="last", align="center", w=wide, lines=2, lh=0.98, font="display", weight=800, track=-0.045)
    line_of_words(k, "top", whole, font="display", weight=800, track=-0.045, shadow="soft")
    if not low:
        return
    ids = words_of(k, "low")
    size = z * 1.12
    # narrow letters on the plate, tucked under the line so that both read as one
    probe = k.text(low, 0, 0, size, font="body", weight=400, track=-0.02, w=wide * 0.86 * min(1.0, float(k.p["size"]) * k.scale))
    k.drop(probe)
    px, h = size * 0.2, probe.cap * 1.62
    w = probe.w + 2 * px
    h += max(0.0, marks(k, probe)[1] + size * 0.05 - (h / 2 - probe.cap / 2 + size * 0.015))  # a tail stays on the plate
    x = k.dw / 2 - w / 2 + float(k.p["shift"]) * k.dw
    x = min(max(x, 44), k.dw - 44 - w)
    y = whole.last + size * 0.17
    plate = k.rect(x, y, w, h, "accent", r=size * 0.05, name="Plate", pivot="l")
    lead = plate.said(ids[0], LEAD)
    plate.enter(0, lead * 0.72, SWIPE, wipe="right", fade=False).leave(0, 0.2, SWIPE, wipe="right", fade=False)
    ink = k.accent2 if len(k.t.colors) > 3 else on(k.accent)
    base = y + probe.cap * 1.31 - size * 0.015
    line = k.text(low, x + px, base, probe.size, font="body", weight=400, track=-0.02, w=99999, color=ink)
    k.drop(line)
    for m, (i, q, qx, qy) in enumerate(each_word(k, line)):
        n = k.text(q, qx, qy, probe.size, font="body", weight=400, track=-0.02, w=99999, color=ink, name=f"Plate word {m + 1}")
        lead = n.said(ids[i], LEAD * (0.5 if i == 0 else 0.8))  # the plate is there first
        n.enter(0, lead, QUINT, dy=size * 0.32).leave(0, 0.14, "smooth")


@tpl("huge_word", "Huge Word", "big_title", "One huge condensed word that builds up from its letters, with a small lead-in and a softer serif half", "editorial magazine condensed anton big word serif red white reel beat page giant spoken",
     {"word": "chaos", "lead": "and it is", "soft": "every day"}, 2.4, ("#E5341F", WHITE, "#0B0C0F"), ("Anton", "Playfair Display"), params={"tone": "white", "page": False}, about={"tone": "white, or accent = the first colour", "page": "true = on a dark page of its own instead of over the picture"}, spoken=("lead", "word", "soft"), keep=(), own_font=True)  # fmt: skip
def _(k: Kit) -> None:
    tone = str(k.p["tone"])
    if tone not in ("white", "accent"):
        raise UserError(f"tone is white or accent, not {tone!r}")
    page = bool(k.p["page"])
    lead, word, soft = k.f["lead"], k.f["word"], k.f["soft"]
    if not word:
        raise UserError("huge_word needs its word", 'text={"word": "chaos"}')
    room = k.dw * (0.74 if page else k.by(0.86, 0.75, 0.82))  # tall: beside the column of buttons of the apps
    z = k.by(560, 520, 500) if page else k.by(300, 330, 300)
    cy = k.dh * (0.47 if page else 0.5)
    if page:
        k.sheet("panel", "Page")
        k.layer("generator", "Page grid", generator={"type": "grid", "params": {"preset": "transparent", "color": "#FFFFFF", "spacing": round(96 * k.u, 1), "major": 0, "opacity": 0.075, "line": 1.6 * k.u, "fade": 0.7}}).enter(0, 0.2, "smooth")
    n = k.text(word, k.dw / 2, cy, z, at="mid", align="center", w=room, lines=1 if page else 2, lh=1.0, case="upper", font="display", weight=400, track=-0.012, color="accent" if tone == "accent" and not page else "ink", shadow="deep", name=word)
    if tone == "accent" and not page:
        n.put("text.glow", {"color": fade(k.accent, 0.55), "blur": 46 * k.u, "dy": 0})
    d = n.said(words_of(k, "word")[0], 0.4)
    letters = max(1, len(word.replace(" ", "")))
    one = min(0.2, d)
    n.enter(0, one, "out_quart", unit="char", st=(d - one) / max(1, letters - 1), order="random", sy=1.9, dy=n.size * 0.1, opacity=[[0, 0, "hold"], [0.12, 0.35, "hold"], [0.4, 1]])
    n.leave(0, 0.18, "smooth", unit="char", st=0.012, order="random", blur=n.size * 0.05)
    n.put("transform.scale", {"expr": "1.045-0.045*ease(p,0,1,0,1,\"out_cubic\")" if not page else "1+0.03*p", "value": 1})
    if lead:
        if page:
            b = k.label(lead, n.x0 + 4, n.y0 - 66, 50, fill="accent", weight=700, r=4, font="plain", name="Lead-in")
            b.enter(0, 0.09, QUINT, dx=-24).leave(0, 0.16, "smooth")  # an empty page looks broken
        else:
            half = k.width(lead, k.by(64, 74), font="plain", weight=600, track=-0.02) / 2
            b = k.text(lead, k.dw / 2, n.y0 - max(34, marks(k, n, k.dw / 2 - half, k.dw / 2 + half)[0] + 22), k.by(64, 74), at="last", align="center", weight=600, track=-0.02, shadow="deep", font="plain", name="Lead-in")
            b.enter(0, b.said(words_of(k, "lead")[0], 0.22), QUINT, scale=1.16).leave(0, 0.16, "smooth")
    if soft:
        size = min(170.0, n.size * 0.3) if page else z * 0.5
        gap = max(size * (0.62 if page else 0.3), marks(k, n)[1] + size * 0.16)
        if page:
            b = k.text(soft, n.x1 - 6, n.y1 + gap, size, at="cap", align="right", w=room, font="body", weight=500, italic=True, color="ink/0.92", name="Soft half")
        else:
            b = k.text(soft, k.dw / 2, n.y1 + gap, size, at="cap", align="center", w=room, lines=1 if k.width(soft, size, font="body", weight=700, track=-0.03) < room / 0.72 else 2, lh=1.0, font="body", weight=700, track=-0.03, shadow="deep", name="Soft half")
        b.enter(0, b.said(words_of(k, "soft")[0], 0.34), QUINT, scale=0.94, blur=size * 0.12).leave(0, 0.18, "smooth", blur=size * 0.08)


@tpl("rolling_number", "Rolling Number", "data", "The digits roll from a number people know to the one that is meant, and stand on the word", "year price count odometer slot wheels from to change counter before after money spoken",
     {"from": "2026", "to": "1940", "label": "when it began"}, 3, ("#2E5BFF", WHITE, "#0B0C0F"), ("Inter", "Inter"), params={"plate": False}, about={"plate": "true = on a plate in the first colour"}, spoken=("from", "to"), keep=())  # fmt: skip
def _(k: Kit) -> None:
    a, b = number(k.f["from"] or "0"), number(k.f["to"] or k.f["from"])
    if not k.f["to"]:
        raise UserError("rolling_number needs both numbers", 'text={"from": "300 €", "to": "150 €"}')
    z = k.by(300, 330, 300)
    ids = (words_of(k, "from"), words_of(k, "to"))
    x, y, room = k.dw / 2, k.dh * k.by(0.5, 0.3, 0.45), k.safe.w
    how: dict[str, Any] = {"align": "center", "at": "mid", "font": "display", "weight": 800, "track": -0.04, "shadow": None if k.p["plate"] else "soft", "features": ["tnum"]}
    size = min(k.text(str(q), x, y, z, w=room, **how).size for q in (k.f["from"], k.f["to"]))
    for q in k.nodes[-2:]:
        k.drop(q)
    color = on(k.accent) if k.p["plate"] else "ink"
    land = k.when[ids[1][0]]
    if ids[0] and land < k.when[ids[0][0]] + 0.45:  # "now 90, it was 300": what is known stands there before the new number is said
        k.when[ids[0][0]] = max(-k.room, land - 0.75)
    turn = min(1.0, max(0.4, land - k.when[ids[0][0]] - 0.1)) if ids[0] else 0.9
    if k.p["plate"]:
        w = max(k.width(str(q), size, font="display", weight=800, track=-0.04) for q in (k.f["from"], k.f["to"])) + size * 0.5
        r = k.rect(x - w / 2, y - size * 0.56, w, size * 1.12, "accent", r=size * 0.06, name="Plate", pivot="l")
        r.enter(0, r.said(ids[0][0], LEAD) * 0.86, SWIPE, wipe="right", fade=False).leave(0, 0.2, SWIPE, wipe="right", fade=False)
    first = k.text(k.f["from"], x, y, size, w=99999, color=color, name="Known number", **how)
    lead = first.said(ids[0][0], LEAD)
    first.enter(0, lead, QUINT, dy=size * 0.4)
    n = k.text(k.f["to"], x, y, size, w=99999, color=color, name="Number", **how)
    turn = n.said(ids[1][0], turn)
    first.d["duration"] = round(max(0.05, n.d["start"] - first.d["start"]), 4)
    first.put("anim_out", {"type": "none", "duration": 0.0})
    n.put("text.counter", {**b.counter(0, turn, a.v, "out_quart"), "roll": True}).put("text.text", "{n}").leave(0, 0.2, "smooth", dy=-size * 0.1)
    if k.f["label"]:
        q = k.text(k.f["label"], x, y + size * 0.62, k.by(52, 60), at="cap", align="center", w=room, lines=2, weight=600, track=-0.02, shadow="soft", name="Label")
        q.enter(0, q.said(ids[1][0], 0.3), QUINT, dy=26).leave(0, 0.18, "smooth")


@tpl("opening_list", "Opening List", "list", "Items open one after the other, each on its word, large enough for a phone; made to stand beside or under a speaker in a window", "steps list items speaker window one by one spoken numbered points method",
     {"items": ["Film", "Cut", "Post"], "title": "Three steps"}, 5, ("#2E5BFF", WHITE, "#0B0C0F"), ("Inter", "Instrument Serif"), params={"numbers": True}, spoken=("items",), optional=(), keep=())  # fmt: skip
def _(k: Kit) -> None:
    items = k.items("items", 6)
    s = k.safe
    area = Box(k.dw * 0.53, s.y0 + 30, s.x1, s.y1 - 30) if k.wide else Box(s.x0, k.dh * 0.5, s.x1 - k.dw * 0.04, k.dh * 0.755) if k.tall else Box(s.x0, k.dh * 0.52, s.x1, s.y1)
    y = area.y0
    if k.f["title"]:
        t = k.text(k.f["title"], area.x0, y, k.by(50, 54), at="cap", weight=600, track=-0.02, w=area.w, color="ink/0.86", shadow="soft", name="Heading")
        t.enter(0, t.said(words_of(k, "items", 0)[0], 0.3, -0.2), QUINT, dy=24)
        y = t.last + 46
    row = min(k.by(150, 158), (area.y1 - y) / max(1, len(items)))
    size = row * 0.62
    fits = []
    left = area.x0 + (row * 0.92 if k.p["numbers"] else 0)
    for q in items:
        p = k.text(q, left, 0, size, w=area.x1 - left, font="display", weight=800, track=-0.04)
        k.drop(p)
        fits.append(p.size)
    size = min(fits)
    for i, q in enumerate(items):
        w0 = words_of(k, "items", i)[0]
        mid = y + row * (i + 0.5)
        rule = k.line(area.x0, y + row * (i + 1), area.x1, 3, "ink/0.32", name=f"Rule {i + 1}")
        rule.enter(0, rule.said(w0, LEAD), SWIPE, sx=0, fade=False)
        if k.p["numbers"]:
            b = k.label(str(i + 1), area.x0, mid, row * 0.44, fill="accent", weight=400, font="Instrument Serif", r=row * 0.06, minw=row * 0.66, h=row * 0.66, px=0, py=0, name=f"Number {i + 1}")
            b.enter(0, b.said(w0, LEAD) * 0.9, SWIPE, wipe="right", fade=False)
        t = k.text(q, left, mid, size, at="mid", w=99999, font="display", weight=800, track=-0.04, shadow="soft", name=f"Item {i + 1}")
        t.rise(0, t.said(w0, LEAD), ease=EXPO)
