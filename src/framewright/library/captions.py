"""Caption styles and the word-timed renderer."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import skia

from ..core import timeline as tl
from ..core import transcript
from ..core.anim import EvalCtx, ease_fn
from ..core.color import mix, parse_color
from ..core.errors import UserError
from ..core.model import CaptionSpec, Clip, Project, Sequence, Shadow, Stroke, TextBox, TextSpec, Word
from ..core.spoken import parse, plain
from ..render.skutil import Raster, paint
from ..render.text import NEUTRAL, Mod, draw_text, layout_text, text_pad

S = dict[str, Any]

# Sizes are px on a 1080-wide (short side) canvas. y is the caption centre, 0..1 of the height.
BASE: S = {
    "name": "", "desc": "", "tags": "", "font": "Montserrat", "weight": 800, "italic": False, "size": 72, "case": "none", "color": "#FFFFFF",
    "gradient": None, "strokes": [], "shadows": [], "glow": None, "box": None, "letter_spacing": 0.0, "line_height": 1.12, "align": "center",
    "max_words": 6, "max_chars": 28, "max_lines": 2, "width": 0.84, "y": 0.72, "y_wide": 0.86, "size_wide": 0.72,
    "mode": "karaoke",  # static | karaoke | fill | word | reveal | typewriter
    "active": None,  # {color, scale, box, radius, y, rot, glow}
    "spoken": None, "upcoming": None,  # {color, opacity}
    "enter": None,  # {type: fade|pop|slide_up|blur|bounce|stamp|wipe, duration}
    "word_in": None,  # same, applied to each word as it is spoken (mode word/reveal)
    "exit": None, "emph": {"color": "#FFD60A"}, "emoji": False, "tilt": 0.0, "extrude": None, "underline_active": None,
    "skip_shown": False,  # leave out the words that a title shows at that moment
    "beside": None,  # face: at the side of the speaker's face, or under the chin where no room is left; needs media_tool detect_faces
}  # fmt: skip


def st(name: str, desc: str, **kw: Any) -> S:
    return {**BASE, "name": name, "desc": desc, **kw}


def ol(w: float, c: str = "#000000", **k: Any) -> S:
    return {"color": c, "width": w, **k}


def sh(blur: float = 10, dy: float = 5, c: str = "#000000B0", dx: float = 0, **k: Any) -> S:
    return {"color": c, "blur": blur, "dx": dx, "dy": dy, **k}


STYLES: dict[str, S] = {
    # --- clean, documentary, corporate
    "clean": st("Clean", "White semi-bold with a soft shadow. Safe default.", font="Inter", weight=700, size=58, mode="static", shadows=[sh(14, 3), sh(4, 1)], max_words=9, max_chars=36, enter={"type": "fade", "duration": 0.12}),
    "netflix": st("Broadcast Subtitle", "Plain subtitle, two lines, low on screen.", font="Inter", weight=500, size=50, mode="static", strokes=[ol(2.5)], shadows=[sh(6, 2)], max_words=14, max_chars=42, y=0.86, y_wide=0.9),
    "boxed": st("Boxed Subtitle", "White on a translucent black box.", font="Inter", weight=600, size=50, mode="static", box={"color": "#000000B8", "mode": "line", "pad_x": 20, "pad_y": 7, "radius": 10}, max_words=10, max_chars=38, y=0.82),
    "documentary": st("Documentary", "Elegant serif, slow fades.", font="Playfair Display", weight=600, size=56, mode="static", shadows=[sh(18, 2)], max_words=10, max_chars=36, enter={"type": "fade", "duration": 0.3}, y=0.8),
    "minimal": st("Minimal Lower", "Small, light, unobtrusive.", font="DM Sans", weight=500, size=42, mode="static", shadows=[sh(10, 1)], max_words=10, max_chars=44, y=0.87),
    "podcast": st("Podcast", "Rounded sans, spoken words brighten.", font="Poppins", weight=700, size=62, mode="karaoke", color="#FFFFFF", upcoming={"opacity": 0.45}, shadows=[sh(16, 3)], max_words=8, max_chars=30),
    "interview": st("Interview Two-tone", "Active word in amber, calm.", font="Manrope", weight=800, size=58, active={"color": "#FFC247"}, shadows=[sh(14, 3)], max_words=8, max_chars=32),
    # --- short-form classics
    "hormozi": st("Bold Pop", "Heavy caps, thick outline, active word in yellow. High-energy talking head.", font="Montserrat", weight=900, size=88, case="upper", strokes=[ol(9)], shadows=[sh(0, 7, "#000000")], active={"color": "#FFE500", "scale": 1.08}, max_words=3, max_chars=18, emph={"color": "#39FF5A"}, enter={"type": "pop", "duration": 0.16}),
    "hormozi_green": st("Bold Pop Green", "As Bold Pop, green active word.", font="Montserrat", weight=900, size=88, case="upper", strokes=[ol(9)], shadows=[sh(0, 7, "#000000")], active={"color": "#2BFF4A", "scale": 1.08}, max_words=3, max_chars=18, enter={"type": "pop", "duration": 0.16}),
    "beast": st("Impact Comic", "Comic caps with chunky outline, one or two words, bouncy.", font="Bangers", weight=400, size=122, case="upper", strokes=[ol(11)], shadows=[sh(0, 9, "#000000")], letter_spacing=0.02, mode="word", max_words=2, max_chars=14, word_in={"type": "pop", "duration": 0.18}, emph={"color": "#FF3B30", "scale": 1.12}),
    "one_word": st("One Word", "A single huge word at a time.", font="Anton", weight=400, size=150, case="upper", strokes=[ol(8)], mode="word", max_words=1, max_chars=16, max_lines=1, word_in={"type": "pop", "duration": 0.12}, y=0.6),
    "one_word_clean": st("One Word Clean", "Single word, no outline, soft shadow.", font="Inter", weight=800, size=120, mode="word", max_words=1, max_lines=1, shadows=[sh(26, 4)], word_in={"type": "blur", "duration": 0.14}, y=0.6),
    "highlight_box": st("Highlight Box", "Rounded colour box jumps to the spoken word.", font="Poppins", weight=800, size=74, strokes=[ol(5)], active={"box": "#7C3AED", "radius": 14}, max_words=4, max_chars=22),
    "highlight_red": st("Highlight Red", "Red box behind the active word, caps.", font="Montserrat", weight=900, size=76, case="upper", strokes=[ol(5)], active={"box": "#FF1E3C", "radius": 10}, max_words=4, max_chars=20),
    "highlight_blue": st("Highlight Blue", "Blue box behind the active word.", font="Inter", weight=800, size=70, strokes=[ol(4)], active={"box": "#0A84FF", "radius": 14}, max_words=5, max_chars=24),
    "tiktok": st("Social Classic", "White text on black rounded lines.", font="Inter", weight=800, size=60, mode="static", box={"color": "#000000", "mode": "line", "pad_x": 22, "pad_y": 6, "radius": 14}, max_words=7, max_chars=26),
    "tiktok_white": st("Social Classic White", "Black text on white rounded lines.", font="Inter", weight=800, size=60, color="#111111", emph={"color": "#FF0050"}, mode="static", box={"color": "#FFFFFF", "mode": "line", "pad_x": 22, "pad_y": 6, "radius": 14}, max_words=7, max_chars=26),
    "karaoke": st("Karaoke Fill", "Words fill with colour as they are spoken.", font="Poppins", weight=800, size=74, mode="fill", active={"color": "#00E5FF"}, spoken={"color": "#00E5FF"}, strokes=[ol(6)], max_words=5, max_chars=24),
    "karaoke_pink": st("Karaoke Pink", "Pink progressive fill.", font="Rubik", weight=800, size=74, mode="fill", active={"color": "#FF4FA3"}, spoken={"color": "#FF4FA3"}, strokes=[ol(6)], max_words=5, max_chars=24),
    "reveal": st("Reveal", "Words appear as they are said.", font="Inter", weight=800, size=70, mode="reveal", word_in={"type": "slide_up", "duration": 0.18}, shadows=[sh(16, 3)], max_words=7, max_chars=26),
    "reveal_blur": st("Soft Reveal", "Words unblur one by one. Calm, premium.", font="Inter", weight=600, size=66, mode="reveal", word_in={"type": "blur", "duration": 0.32}, shadows=[sh(22, 2, "#00000080")], max_words=8, max_chars=28, letter_spacing=-0.02),
    "typewriter": st("Typewriter", "Monospace letters typed in time with speech.", font="JetBrains Mono", weight=700, size=54, mode="typewriter", box={"color": "#000000C8", "mode": "line", "pad_x": 16, "pad_y": 6, "radius": 4}, max_words=7, max_chars=26, align="left"),
    # --- colour and glow
    "neon": st("Neon", "Glowing outline letters.", font="Righteous", weight=400, size=78, color="#FFFFFF", glow={"color": "#00F0FF", "blur": 34}, active={"color": "#FFF36B"}, max_words=4, max_chars=20),
    "neon_pink": st("Neon Pink", "Pink club glow.", font="Pacifico", weight=400, size=80, glow={"color": "#FF2BD6", "blur": 36}, active={"color": "#FFE3F8"}, max_words=4, max_chars=20),
    "glow_active": st("Glow Word", "Active word lights up.", font="Outfit", weight=800, size=74, upcoming={"opacity": 0.55}, active={"color": "#FFF7D6", "scale": 1.06, "glow": "#FFB300"}, shadows=[sh(14, 3)], max_words=5, max_chars=24),
    "gradient": st("Gradient", "Orange to pink letters.", font="Montserrat", weight=900, size=82, gradient={"colors": ["#FFB347", "#FF2E63"], "angle": 90, "per": "line"}, strokes=[ol(6, "#1A0010")], mode="static", max_words=4, max_chars=20, enter={"type": "pop", "duration": 0.18}),
    "gold": st("Gold Luxe", "Gold gradient serif.", font="Cinzel", weight=800, size=70, gradient={"colors": ["#FFF3B0", "#D4A017", "#8A5A00"], "angle": 90, "per": "line"}, shadows=[sh(12, 4)], mode="static", max_words=5, max_chars=24, enter={"type": "fade", "duration": 0.25}),
    "ice": st("Ice", "Cold blue gradient with frosty outline.", font="Oswald", weight=700, size=80, case="upper", gradient={"colors": ["#FFFFFF", "#7FD7FF"], "angle": 90, "per": "line"}, strokes=[ol(5, "#083B66")], mode="static", max_words=5, max_chars=24),
    "fire": st("Fire", "Red-orange caps for hype.", font="Anton", weight=400, size=96, case="upper", gradient={"colors": ["#FFE259", "#FF5A00", "#D00000"], "angle": 90, "per": "line"}, strokes=[ol(7, "#200000")], mode="static", max_words=3, max_chars=18, enter={"type": "stamp", "duration": 0.16}),
    # --- playful
    "bounce": st("Bounce", "Each word hops as it is spoken.", font="Fredoka", weight=700, size=80, strokes=[ol(8, "#3B1D8F")], active={"color": "#FFE14D", "y": -0.16, "scale": 1.1}, max_words=4, max_chars=20),
    "bubble": st("Bubble", "Rounded cartoon letters.", font="Titan One", weight=400, size=80, strokes=[ol(9, "#0A2A66")], shadows=[sh(0, 8, "#0A2A66")], active={"color": "#8CF7FF"}, max_words=4, max_chars=20),
    "sticker": st("Sticker", "White-edged cut-out letters.", font="Luckiest Guy", weight=400, size=88, color="#FF2D55", strokes=[ol(12, "#FFFFFF")], shadows=[sh(10, 6)], mode="word", max_words=2, max_chars=14, word_in={"type": "pop", "duration": 0.16}),
    "marker": st("Marker", "Hand-written with highlighter on key words.", font="Permanent Marker", weight=400, size=70, shadows=[sh(8, 3)], active={"box": "#FFEB3BCC", "radius": 4, "color": "#111111"}, max_words=5, max_chars=24, tilt=-2),
    "handwritten": st("Handwritten", "Casual script.", font="Caveat", weight=700, size=92, shadows=[sh(12, 3)], mode="reveal", word_in={"type": "fade", "duration": 0.15}, max_words=6, max_chars=28),
    "comic": st("Comic Panel", "Yellow box, black comic caps.", font="Bangers", weight=400, size=76, case="upper", color="#111111", emph={"color": "#D00000"}, box={"color": "#FFE600", "mode": "block", "pad_x": 26, "pad_y": 10, "radius": 4, "stroke": {"color": "#111111", "width": 5, "position": "center"}}, mode="static", max_words=5, max_chars=22, tilt=-2, enter={"type": "pop", "duration": 0.16}),
    "kids": st("Kids", "Colourful, soft and big.", font="Fredoka", weight=700, size=88, color="#FFFFFF", strokes=[ol(9, "#FF6B6B")], active={"color": "#FFE66D", "scale": 1.12}, max_words=3, max_chars=18),
    # --- modern editorial
    "editorial": st("Editorial Serif", "Large italic serif mixed for emphasis.", font="Instrument Serif", weight=400, size=92, mode="reveal", word_in={"type": "blur", "duration": 0.25}, emph={"color": "#FFFFFF", "italic": True, "scale": 1.08}, shadows=[sh(20, 2, "#00000090")], max_words=6, max_chars=24, y=0.62),
    "luxury": st("Luxury", "Wide-tracked thin capitals.", font="Montserrat", weight=500, size=44, case="upper", letter_spacing=0.22, mode="static", shadows=[sh(14, 1)], enter={"type": "blur", "duration": 0.35}, max_words=5, max_chars=24),
    "swiss": st("Swiss", "Tight grotesque, left aligned, big.", font="Inter", weight=800, size=92, letter_spacing=-0.045, line_height=0.98, align="left", mode="reveal", word_in={"type": "slide_up", "duration": 0.16}, max_words=7, max_chars=18, max_lines=3, shadows=[sh(24, 0, "#00000066")]),
    "condensed": st("Condensed Italic", "Sports-style slanted caps.", font="Barlow Condensed", weight=900, italic=True, size=104, case="upper", strokes=[ol(5)], active={"color": "#C6FF00"}, max_words=4, max_chars=20),
    "tech": st("Tech", "Geometric grotesk, cyan active word.", font="Space Grotesk", weight=700, size=66, active={"color": "#5CF2E3"}, upcoming={"opacity": 0.5}, shadows=[sh(12, 2)], max_words=6, max_chars=26),
    "glass": st("Glass Pill", "Frosted translucent pill.", font="Inter", weight=700, size=58, mode="karaoke", upcoming={"opacity": 0.6}, box={"color": "#FFFFFF33", "mode": "block", "pad_x": 34, "pad_y": 18, "radius": 34, "stroke": {"color": "#FFFFFF66", "width": 2, "position": "center"}}, max_words=6, max_chars=26),
    "duo": st("Duo Tone", "Spoken words dim, active word pops.", font="Sora", weight=800, size=68, spoken={"opacity": 0.55}, active={"color": "#FFFFFF", "scale": 1.05}, upcoming={"opacity": 0.55}, shadows=[sh(14, 2)], max_words=5, max_chars=24),
    "underline": st("Underline", "A line runs under the spoken word.", font="Poppins", weight=700, size=68, underline_active="#FFD60A", shadows=[sh(14, 2)], max_words=5, max_chars=24),
    "news": st("News Ticker", "White on a red strap.", font="Oswald", weight=600, size=58, case="upper", emph={"color": "#FFE08A"}, box={"color": "#C8102E", "mode": "block", "pad_x": 26, "pad_y": 12, "radius": 0}, mode="static", max_words=8, max_chars=30, y=0.84, enter={"type": "wipe", "duration": 0.2}),
    "beside_face": st("Beside the Face", "Small and calm, at the side of the speaker's face, where the eye already is; without room there, on a dark label under the chin.", font="Inter", weight=700, size=60, beside="face", skip_shown=True, mode="reveal", word_in={"type": "slide_up", "duration": 0.12}, letter_spacing=-0.02, line_height=1.06, shadows=[sh(6, 1, "#000000B8"), sh(34, 2, "#000000A0")], max_words=4, max_chars=16, max_lines=3),
    "spread": st("Spread Line", "One line across a wide picture; the key word turns into its colour as it is said.", font="Inter", weight=500, size=88, color="#E9EDF2", letter_spacing=-0.02, mode="reveal", word_in={"type": "fade", "duration": 0.06}, emph={"color": "#FFD23F", "weight": 800, "flip": 0.16}, skip_shown=True, shadows=[sh(26, 0, "#000000CC")], max_words=4, max_chars=30, max_lines=1, y=0.7, y_wide=0.905, size_wide=0.76),
    # --- retro and games
    "retro": st("Retro 3D", "Seventies letters with deep shadow.", font="Righteous", weight=400, size=84, color="#FFE8B0", extrude={"depth": 12, "angle": 55, "color": "#C2410C"}, strokes=[ol(3, "#5B1A00")], mode="static", max_words=4, max_chars=20, enter={"type": "pop", "duration": 0.2}),
    "pixel": st("Pixel", "8-bit game font.", font="Press Start 2P", weight=400, size=44, case="upper", shadows=[sh(0, 6, "#000000")], active={"color": "#7CFF00"}, line_height=1.5, max_words=4, max_chars=16),
    "terminal": st("Terminal", "Green phosphor text.", font="VT323", weight=400, size=76, color="#54FF7A", glow={"color": "#1BD14A", "blur": 18}, mode="typewriter", box={"color": "#001A08D0", "mode": "line", "pad_x": 14, "pad_y": 2, "radius": 2}, max_words=6, max_chars=26, align="left"),
    "typed_note": st("Typed Note", "Old typewriter on paper.", font="Special Elite", weight=400, size=56, color="#1C1A17", emph={"color": "#B3261E"}, box={"color": "#F4ECD8F2", "mode": "line", "pad_x": 16, "pad_y": 4, "radius": 2}, mode="typewriter", max_words=7, max_chars=28),
    "vhs": st("VHS", "Camcorder font with colour offset.", font="VT323", weight=400, size=84, case="upper", strokes=[{"color": "#FF004D", "width": 1, "dx": -4, "dy": 0}, {"color": "#00E5FF", "width": 1, "dx": 4, "dy": 0}], mode="static", max_words=6, max_chars=24),
    "horror": st("Horror", "Typewritten blood red out of the dark.", font="Special Elite", weight=400, size=104, color="#F01535", shadows=[sh(40, 0, "#000000"), sh(12, 0, "#000000")], mode="word", max_words=2, word_in={"type": "fade", "duration": 0.25}),
}  # fmt: skip


def listing() -> list[dict[str, Any]]:
    return [{"id": k, "name": v["name"], "desc": v["desc"], "mode": v["mode"], "font": v["font"]} for k, v in STYLES.items()]


def resolve_style(spec: CaptionSpec, doc: Project | None = None) -> S:
    base = STYLES.get(spec.style)
    if base is None and doc and isinstance(doc.brand.get("caption_styles"), dict) and spec.style in doc.brand["caption_styles"]:
        own = doc.brand["caption_styles"][spec.style]
        base = {**STYLES.get(own.get("based_on", "clean"), BASE), **{k: v for k, v in own.items() if k != "based_on"}}
    if base is None:
        raise UserError(f"Unknown caption style {spec.style!r}", f"Styles: {', '.join(STYLES)}")
    bad = [k for k in spec.overrides if k not in BASE]
    if bad:
        raise UserError(f"Caption style has no field {', '.join(map(repr, bad))}", f"Fields: {', '.join(k for k in BASE if k not in ('name', 'desc', 'tags'))}")
    s = {**base, **({"font": doc.words_font() or "Inter"} if doc and doc.font and base["font"] == "Inter" and spec.style in STYLES else {}), **spec.overrides}
    for k in ("max_words", "max_chars", "max_lines"):
        v = getattr(spec, k)
        if v:
            s[k] = v
    return s


def style_y(c: Clip, seq: Sequence) -> float:
    assert c.captions
    s = resolve_style(c.captions, None) if c.captions.style in STYLES else {**BASE, **c.captions.overrides}
    y = s["y_wide"] if seq.width > seq.height and "y" not in c.captions.overrides else s["y"]
    if isinstance(y, str) and y.strip().endswith("%"):
        y = float(y.strip()[:-1]) / 100
    y = float(y)
    return y / seq.height if abs(y) > 2 else y  # canvas pixels work here as they do for every other position


UNITS = {
    "size, strokes.width, shadows, glow.blur, box.pad_x/pad_y/radius": "px on a canvas 1080 px across its short side; scaled to yours",
    "y, y_wide": "height of the caption centre: 0..1 of the frame, or canvas px, or \"72%\". y_wide is used on landscape canvases when y is not set",
    "width": "widest line, 0..1 of the frame", "size_wide": "factor on size for landscape canvases", "weight": "100-900", "letter_spacing": "em",
    "line_height": "factor", "max_words, max_chars, max_lines": "per page / per line / per page", "enter.duration, exit.duration": "seconds",
    "enter.type, exit.type": "fade, pop, bounce, slide_up, blur, stamp, wipe", "active": "the word being said: color, scale, box (colour), radius, y",
    "emph": "keywords: color, scale, font, weight, italic; flip = seconds in which the word turns over into its colour when it is said",
    "beside": "\"face\": captions keep to the side of the speaker's face and ride with the camera, under the chin where there is no room; media_tool detect_faces first", "tilt": "degrees", "mode": "static, karaoke (active word marked), fill, word, reveal, typewriter",
}


# --------------------------------------------------------------------------- pages


class Page:
    __slots__ = ("end", "start", "words")

    def __init__(self, words: list[Word]):
        self.words = words
        self.start = words[0].t0
        self.end = words[-1].t1


_pages: OrderedDict[str, list[Page]] = OrderedDict()


def words_for(doc: Project, seq: Sequence, c: Clip) -> list[Word]:
    """Words shown by a caption clip, in sequence time."""
    sp = c.captions
    assert sp
    if sp.source == "timeline":
        ws = transcript.timeline_words(doc, seq, sp.tracks, sp.lang)
        return [w for w in ws if w.t1 > c.start and w.t0 < c.end]
    base = sp.words if sp.source == "words" else sp.cues
    return [w.model_copy(update={"t0": w.t0 + c.start, "t1": w.t1 + c.start}) for w in base]


def spoken(w: str) -> str:
    return w.lower().replace("’", "'").strip(".,!?;:…\"'()-–—")


def phrase_hits(words: list[Word], phrases: list[str]) -> list[tuple[int, int]]:
    """(first, last) word index of every place a phrase is said."""
    ts = [spoken(w.text) for w in words]
    out = []
    for p in phrases:
        ps = [spoken(q) for q in p.split() if spoken(q)]
        out += [(i, i + len(ps) - 1) for i in range(len(ts) - len(ps) + 1) if ps and ts[i : i + len(ps)] == ps]
    return out


def paginate(words: list[Word], s: S, min_gap: float, cues: bool = False, keep: list[str] | None = None, breaks: list[float] | None = None) -> list[Page]:
    if cues:
        return [Page([w]) for w in words]
    pages: list[Page] = []
    cur: list[Word] = []

    def width(ws: list[Word]) -> int:
        return sum(len(w.text) for w in ws) + max(0, len(ws) - 1)

    limit = s["max_chars"] * (s["max_lines"] if s["max_words"] > 4 else 1) if s["mode"] != "word" else s["max_chars"]
    glued = {i: b for a, b in phrase_hits(words, keep or []) for i in range(a, b + 1)}  # word -> last word of its phrase
    first = {a: b for a, b in phrase_hits(words, keep or [])}
    cut_at = {min(range(len(words)), key=lambda i: abs(words[i].t0 - t)) for t in breaks or []} if words else set()
    for n, w in enumerate(words):
        if cur and n in cut_at:
            pages.append(Page(cur))
            cur = []
        elif cur and n in glued and n not in first:
            pass  # inside a phrase that stays together
        elif cur and n in first and (len(cur) + first[n] - n + 1 > s["max_words"] or width([*cur, *words[n : first[n] + 1]]) > limit):
            pages.append(Page(cur))
            cur = []
        elif cur:
            last = cur[-1]
            strong = last.text[-1:] in ".?!…"
            soft = last.text[-1:] in ",;:—"
            full = len(cur) >= s["max_words"] or width([*cur, w]) > limit
            if full or w.t0 - last.t1 > min_gap or strong or (soft and len(cur) >= max(2, s["max_words"] * 0.6)) or w.speaker != last.speaker:
                pages.append(Page(cur))
                cur = []
        cur.append(w)
    if cur:
        # avoid leaving one short word alone at the end of a sentence
        if len(cur) == 1 and pages and not cut_at and s["max_words"] >= 4 and cur[0].t0 - pages[-1].end < 0.3 and len(pages[-1].words) >= s["max_words"] and len(cur[0].text) <= 6 and pages[-1].words[-1].text[-1:] not in ".?!…":
            cur.insert(0, pages[-1].words.pop())
            pages[-1] = Page(pages[-1].words)
        pages.append(Page(cur))
    for a, b in zip(pages, pages[1:]):
        # hold through short gaps so captions do not flicker
        a.end = b.start if b.start - a.end < 0.45 else min(a.end + 0.25, b.start)
    if pages:
        pages[-1].end += 0.3
    return pages


def leave_with_shot(pages: list[Page], seq: Sequence) -> None:
    """A line that has been spoken goes when its shot goes, instead of lingering over the next speaker's face."""
    cuts = []
    for t in seq.tracks:
        cs = sorted((c for c in t.clips if c.enabled and c.kind in ("video", "image", "sequence")), key=lambda c: c.start) if t.type == "video" else []
        for a, b in zip(cs, cs[1:]):
            same = a.asset == b.asset and abs(b.src_in - tl.source_range(a)[1]) < 0.05 and abs(b.start - a.end) < 1e-3
            if not same:  # a split inside one shot is not a visible cut
                cuts.append(b.start)
    for pg in pages:
        if pg.words:
            # word ends are uncertain by a few hundredths, and a tail that short is not worth a line over the wrong picture
            end = max(pg.words[-1].t0 + 0.1, pg.words[-1].t1 - 0.25)
            hit = min((x for x in cuts if end <= x < pg.end), default=None)
            if hit is not None:
                pg.end = max(hit, pg.start + 0.05)


def titled(seq: Sequence) -> list[tuple[float, str]]:
    """Words that titles show on the moment they are said: (sequence time of the word, its letters)."""
    out = []
    for t in seq.tracks:
        for c in t.clips if t.type == "video" and not t.hidden else []:
            if c.enabled and c.kind == "text" and c.text and "start" in c.ties and c.group:
                r = parse(c.ties["start"].at)
                shows = c.text.text
                if c.text.counter:
                    v = float(c.text.counter.get("to", 0))
                    shows = str(int(v)) if v == int(v) else str(v)
                for w in shows.split() if r.edge == "start" else []:
                    out.append((c.start - r.off, plain(w)))
    return out


def full_pages(seq: Sequence) -> list[tuple[float, float]]:
    """From when to when a page of its own fills the picture: it speaks for itself."""
    return [(x.start, x.end) for t in seq.tracks if not t.hidden for x in t.clips if x.enabled and x.name == "Page" and x.group and x.kind == "shape"]


def written(seq: Sequence) -> list[tuple[float, float, list[str], bool]]:
    """Whole lines that stand in the picture: (from, to, words, whether they came for a spoken word). Who hears a line and reads it needs no third copy."""
    lines = []
    for t in seq.tracks:
        for c in t.clips if t.type == "video" and not t.hidden else []:
            tied = bool(c.group and "start" in c.ties)
            if c.enabled and c.kind == "text" and c.text and len(ws := [q for q in (plain(w) for w in c.text.text.split()) if q]) > (0 if tied else 2):
                lines.append((c.start, c.end, ws, tied))
    return lines


def _read_out(ws: list[Word], lines: list[tuple[float, float, list[str], bool]]) -> set[int]:
    """Places of the words that are said while the line that holds them can be read: runs of three words and more, and a short line that came on its word."""
    out: set[int] = set()
    said = [plain(w.text) for w in ws]
    for a, b, line, tied in lines:
        near = [i for i, w in enumerate(ws) if a - 0.35 <= w.t0 < b]
        for i in near:
            for j in range(len(line)):
                n = 0
                while i + n <= near[-1] and j + n < len(line) and said[i + n] == line[j + n]:
                    n += 1
                if n > 2 or (tied and n == len(line) > 1):
                    out |= {*range(i, i + n)}
        if tied and len(line) < 3:  # a word of substance that can be read in a title now, also when the title came a little earlier
            out |= {i for i in near if len(said[i]) > 3 and said[i] in line}
    return out


def pages_for(doc: Project, seq: Sequence, c: Clip) -> tuple[list[Page], S]:
    sp = c.captions
    assert sp
    s = resolve_style(sp, doc)
    key = json.dumps([c.model_dump(mode="json", include={"start", "duration", "captions"}), s, transcript.stamp(doc) if sp.source == "timeline" else 0, [titled(seq), written(seq), full_pages(seq)] if s["skip_shown"] else 0, [[t.id, t.muted, t.solo, [x.model_dump(mode="json", include={"asset", "start", "duration", "src_in", "retime", "enabled", "audio", "sequence"}, exclude_defaults=True) for x in t.clips]] for t in seq.tracks] if sp.source == "timeline" else 0], default=str)
    hit = _pages.get(key)
    if hit is None:
        ws = words_for(doc, seq, c)
        gaps: list[float] = []
        pages: list[tuple[float, float]] = []
        if s["skip_shown"]:
            every, read, shown = ws, _read_out(ws, written(seq)), titled(seq)
            pages = full_pages(seq)
            keep = [i not in read and not any(abs(w.t0 - t) < 0.045 and x == plain(w.text) for t, x in shown) and not any(a - 0.05 <= w.t0 < b for a, b in pages) for i, w in enumerate(every)]
            ws = [w for w, k in zip(every, keep) if k]
            gaps = [w.t0 for i, w in enumerate(every) if i and keep[i] and not keep[i - 1]]  # what stood around a word that is gone does not run on as one line
        strong = {i for a, b in phrase_hits(ws, sp.keywords) for i in range(a, b + 1)}
        bad = {k.lower() for k in sp.censor}
        for i, w in enumerate(ws):
            t = spoken(w.text)
            if i in strong:
                w.emph = True
            if t in bad:
                w.text = w.text[0] + "*" * max(1, len(t) - 1)
        hit = paginate(ws, s, sp.min_gap, sp.source == "cues", sp.keep, [*(sp.breaks or []), *gaps])
        if sp.source == "timeline":
            leave_with_shot(hit, seq)
        for a, _ in pages if s["skip_shown"] else []:
            for q in hit:
                if q.start < a < q.end:
                    q.end = a
        _pages[key] = hit
        while len(_pages) > 32:
            _pages.popitem(last=False)
    return hit, s


# --------------------------------------------------------------------------- drawing


def _enter(e: S | None, x: float) -> Mod:
    """Entry state after x seconds."""
    if not e or x >= e["duration"]:
        return NEUTRAL
    p = max(0.0, x / max(1e-3, e["duration"]))
    k = e["type"]
    if k == "fade":
        return Mod(opacity=p)
    if k == "pop":
        z = 0.72 + 0.28 * ease_fn("out_back")(p)
        return Mod(sx=z, sy=z, opacity=min(1, p * 3))
    if k == "bounce":
        return Mod(y=0.5 * (1 - ease_fn("out_back")(p)), opacity=min(1, p * 3))
    if k == "slide_up":
        return Mod(y=0.35 * (1 - ease_fn("out_cubic")(p)), opacity=p)
    if k == "blur":
        return Mod(blur=0.28 * (1 - p) ** 2, opacity=ease_fn("out_quad")(p))
    if k == "stamp":
        z = 1 + 0.7 * (1 - ease_fn("in_quart")(p))
        return Mod(sx=z, sy=z, opacity=min(1, p * 2.5))
    if k == "wipe":
        return Mod(wipe=(0, 0, 1 - ease_fn("in_out_cubic")(p), 0))
    raise UserError(f"Unknown caption entry animation {k!r}", "Use fade, pop, bounce, slide_up, blur, stamp or wipe")


def _room(s: S) -> float:
    """Extra space between words (em) so a word that grows or gets a box never touches its neighbours."""
    a = s["active"] or {}
    big = max(float(a.get("scale", 1.0)), float((s["emph"] or {}).get("scale", 1.0)))
    return (big - 1) * 1.6 + (0.1 if a.get("box") else 0.0) + (0.04 if big > 1 else 0.0)


@dataclass
class Spot:
    """Where a page stands when it keeps to a face: a point on the canvas, how the lines run from there, and their room in px."""

    x: float
    y: float
    align: str
    width: float


def page_at(doc: Project, seq: Sequence, c: Clip, T: float, cache: dict[Any, Any] | None = None) -> tuple[Page | None, S]:
    # The caller's cache lives as long as its document, so pages are worked out once and not per frame.
    if cache is not None and (seq.id, c.id) in cache:
        pages, s = cache[seq.id, c.id]
    else:
        pages, s = pages_for(doc, seq, c)
        if cache is not None:
            cache[seq.id, c.id] = (pages, s)
    return next((p for p in pages if p.start - 0.02 <= T < p.end), None), s


def side_of(face: tuple[float, float, float, float], seq: Sequence, need: float) -> str:
    """right, left or below: where beside a face box (canvas px) a page has the room it needs. Apps cover the right edge further down."""
    k = min(seq.width, seq.height) / 1080
    x0, _, x1, _ = face
    edge = 40 * k
    right, left = seq.width - 70 * k - x1 - edge, x0 - edge - 70 * k
    best = max(left, right)
    return "below" if best < need else "right" if right >= left else "left"


def spot_for(side: str, face: tuple[float, float, float, float], seq: Sequence, size: float) -> Spot:
    k = min(seq.width, seq.height) / 1080
    x0, y0, x1, y1 = face
    edge, h = 40 * k, y1 - y0
    if side == "below":
        y = min(max(y1 + h * 0.1 + size * 1.2, seq.height * 0.3), seq.height * 0.735)
        cx = min(max((x0 + x1) / 2, seq.width * 0.36), seq.width * 0.56)
        return Spot(cx, y, "center", 2 * min(cx - 70 * k, seq.width - 200 * k - cx))
    y = min(max(y0 + h * 0.62, seq.height * 0.16), seq.height * 0.7)
    if side == "right":
        far = seq.width - (70 if y + size * 1.7 < 830 / 1920 * seq.height or seq.width >= seq.height else 200) * k
        return Spot(x1 + edge, y, "left", max(size * 2.6, far - x1 - edge))
    return Spot(x0 - edge, y, "right", max(size * 2.6, x0 - edge - 70 * k))


def widest(words: list[Word], s: S, ref: float) -> float:
    """Room the longest word of a page needs so that it is still easy to read, px."""
    return max(300 * ref, max((len(w.text) for w in words), default=1) * s["size"] * ref * 0.58)


def render_captions(doc: Project, seq: Sequence, c: Clip, ctx: EvalCtx, k: float, cache: dict[Any, Any] | None = None, spot: Spot | None = None) -> tuple[np.ndarray, float, float, float] | None:
    sp = c.captions
    assert sp
    T = ctx.T
    if any(a <= T < b for a, b in sp.hide):
        return None
    pg, s = page_at(doc, seq, c, T, cache)
    if pg is None:
        return None
    if spot:
        s = {**s, "align": spot.align, "width": spot.width / seq.width}
        if spot.align == "center" and not s["box"]:  # under the chin the lines lie on clothes, whose colour nobody knows
            s |= {"size": s["size"] * 1.12, "box": {"color": "#0B0C0FD9", "mode": "line", "pad_x": 20, "pad_y": 8, "radius": 14, "grow": True}, "shadows": []}
    ref = min(seq.width, seq.height) / 1080 * (s["size_wide"] if seq.width > seq.height else 1.0)
    mode = s["mode"]
    case = s["case"]
    texts = [_case(w.text, case) for w in pg.words]
    active = max((i for i, w in enumerate(pg.words) if w.t0 <= T + 0.02), default=0)
    words = pg.words
    if mode == "word" and s["max_words"] == 1:
        words, texts, active = [words[active]], [texts[active]], 0
    joined = " ".join(texts)
    if not joined.strip():
        return None

    def px(v: Any) -> Any:
        return v * ref

    size = px(s["size"])
    spec = TextSpec(
        text=joined, font=s["font"], weight=s["weight"], italic=s["italic"], size=size, color=s["color"], gradient=s["gradient"], align=s["align"],
        line_height=s["line_height"], letter_spacing=s["letter_spacing"], word_spacing=_room(s), max_width=seq.width * s["width"], max_lines=None,
        strokes=[Stroke(**{**q, "width": px(q["width"]), "dx": px(q.get("dx", 0)), "dy": px(q.get("dy", 0))}) for q in s["strokes"]],
        shadows=[Shadow(**{**q, "blur": px(q["blur"]), "dx": px(q["dx"]), "dy": px(q["dy"])}) for q in s["shadows"]],
        glow=Shadow(**{**s["glow"], "blur": px(s["glow"]["blur"]), "dy": 0}) if s["glow"] else None,
        extrude={**s["extrude"], "depth": px(s["extrude"]["depth"])} if s["extrude"] else None,
        fit=True, max_height=size * s["line_height"] * (s["max_lines"] + 0.2),
    )  # fmt: skip
    if s["box"]:
        b = s["box"]
        spec.box = TextBox(**{**b, "pad_x": px(b["pad_x"]), "pad_y": px(b["pad_y"]), "radius": px(b["radius"]), **({"stroke": Stroke(**{**b["stroke"], "width": px(b["stroke"]["width"])})} if b.get("stroke") else {})})
    emph = s["emph"] or {}
    if emph.get("italic") or emph.get("font") or emph.get("weight"):
        from ..core.model import Span

        pos = 0
        for w, t in zip(words, texts):
            if w.emph:
                spec.spans.append(Span(start=pos, end=pos + len(t), italic=emph.get("italic"), font=emph.get("font"), weight=emph.get("weight")))
            pos += len(t) + 1
    lay = layout_text(spec, ctx)
    # map layout words (which may split at hyphens or CJK) back to caption words
    owner: list[int] = []
    bounds = []
    pos = 0
    for t in texts:
        bounds.append((pos, pos + len(t)))
        pos += len(t) + 1
    for cl in lay.clusters:
        i = next((j for j, (a, b) in enumerate(bounds) if a <= cl.ci < b), 0)
        while len(owner) <= cl.word:
            owner.append(i)
        owner[cl.word] = i
    act = s["active"] or {}
    pad = text_pad(spec, ctx, True, lay.size)
    emoji = next((w.emoji for w in words if w.emoji), None) if s["emoji"] or any(w.emoji for w in words) else None
    top = lay.size * 1.5 if emoji else 0.0
    r = Raster(math.ceil((lay.w + 2 * pad) * k), math.ceil((lay.h + 2 * pad + top) * k))
    cv = r.canvas
    cv.scale(k, k)
    cv.translate(pad, pad + top)
    page_mod = _enter(s["enter"], T - pg.start) if mode != "word" or s["max_words"] > 1 else NEUTRAL
    if s["exit"] and pg.end - T < s["exit"]["duration"]:
        page_mod = _enter(s["exit"], pg.end - T)
    if page_mod.opacity < 1:
        cv.saveLayerAlpha(None, int(page_mod.opacity * 255))
    if page_mod is not NEUTRAL or s["tilt"]:
        cx, cy = lay.w / 2, lay.h / 2
        cv.translate(cx + page_mod.x * lay.size, cy + page_mod.y * lay.size)
        cv.rotate(page_mod.rot + s["tilt"])
        cv.scale(page_mod.sx, page_mod.sy)
        cv.translate(-cx, -cy)
    if page_mod.wipe[2] > 0:
        cv.clipRect(skia.Rect.MakeLTRB(-pad, -pad, -pad + (lay.w + 2 * pad) * (1 - page_mod.wipe[2]), lay.h + pad))
    if page_mod.blur > 0:
        p0 = skia.Paint()
        p0.setImageFilter(skia.ImageFilters.Blur(page_mod.blur * lay.size, page_mod.blur * lay.size))
        cv.saveLayer(None, p0)

    base_col = parse_color(s["color"])
    word_boxes: dict[int, skia.Rect] = {}
    for wi, i in enumerate(owner):
        b = lay.words[wi].rect
        if i in word_boxes and lay.words[wi].line == lay.words[owner.index(i)].line:
            q = word_boxes[i]
            word_boxes[i] = skia.Rect.MakeLTRB(min(q.left(), b.left()), min(q.top(), b.top()), max(q.right(), b.right()), max(q.bottom(), b.bottom()))
        elif i not in word_boxes:
            word_boxes[i] = b
    cur = words[active]
    since = T - cur.t0
    if act.get("box") and mode != "static" and active in word_boxes and since >= -0.02:
        b = word_boxes[active]
        z = 0.85 + 0.15 * ease_fn("out_back")(min(1.0, max(0.0, since) / 0.12))
        px_, py_ = lay.size * 0.16, lay.size * 0.02
        w2, h2 = (b.width() / 2 + px_) * z, (b.height() / 2 + py_) * z
        cv.drawRoundRect(skia.Rect.MakeLTRB(b.centerX() - w2, b.centerY() - h2, b.centerX() + w2, b.centerY() + h2), px(act.get("radius", 12)), px(act.get("radius", 12)), paint(parse_color(act["box"])))
    if s["underline_active"] and active in word_boxes:
        b = word_boxes[active]
        f = ease_fn("out_cubic")(min(1.0, max(0.0, since) / 0.18))
        cv.drawRoundRect(skia.Rect.MakeXYWH(b.left(), b.bottom() - lay.size * 0.04, b.width() * f, lay.size * 0.09), lay.size, lay.size, paint(parse_color(s["underline_active"])))

    spk = sp.speaker_colors

    def mod_for(wi: int) -> Mod:
        i = owner[wi] if wi < len(owner) else 0
        w = words[i]
        m = Mod()
        said = T - w.t0
        col = parse_color(spk[w.speaker]) if w.speaker and w.speaker in spk else None
        state = "active" if i == active and said >= -0.02 else "spoken" if said >= 0 else "upcoming"
        if mode in ("reveal", "word"):
            if said < -0.02 and mode == "reveal":
                return Mod(opacity=0)
            e = _enter(s["word_in"], said if mode == "reveal" or len(words) == 1 else T - pg.start)
            m = Mod(e.x, e.y, e.sx, e.sy, e.rot, e.opacity, e.blur * lay.size)
        if mode in ("karaoke", "fill"):
            if state == "active" and act:
                q = ease_fn("out_back")(min(1.0, max(0.0, said) / 0.12))
                if act.get("scale"):
                    m.sx = m.sy = 1 + (act["scale"] - 1) * q
                if act.get("y"):
                    m.y = act["y"] * math.sin(min(1.0, max(0.0, said) / max(0.12, min(0.35, w.t1 - w.t0))) * math.pi)
                if act.get("rot"):
                    m.rot = act["rot"] * q
                if act.get("color"):
                    col = mix(col or base_col, parse_color(act["color"]), min(1.0, max(0.0, said) / 0.06))
            elif state == "spoken" and s["spoken"]:
                col = parse_color(s["spoken"]["color"]) if s["spoken"].get("color") else col
                m.opacity *= s["spoken"].get("opacity", 1.0)
            elif state == "upcoming" and s["upcoming"]:
                col = parse_color(s["upcoming"]["color"]) if s["upcoming"].get("color") else col
                m.opacity *= s["upcoming"].get("opacity", 1.0)
        if w.emph and emph:
            turn = float(emph.get("flip") or 0)
            if turn and said < turn:  # turns over like a card: its own colour until it stands on edge
                m.sy *= max(0.02, abs(math.cos(math.pi * max(0.0, said) / turn)))
            if emph.get("color") and said >= turn / 2 and not (state == "active" and act.get("color")):
                col = parse_color(emph["color"])
            if emph.get("scale"):
                m.sx *= emph["scale"]
                m.sy *= emph["scale"]
        m.color = col
        return m

    if mode == "typewriter":
        n_done = 0.0
        for i, w in enumerate(words):
            if T >= w.t1:
                n_done = bounds[i][1] + 1
            elif T >= w.t0:
                n_done = bounds[i][0] + (T - w.t0) / max(0.05, w.t1 - w.t0) * (bounds[i][1] - bounds[i][0])
                break
            else:
                break
        chars = [cl.ci for cl in lay.clusters]
        draw_text(cv, lay, spec, ctx, lambda ci: NEUTRAL if chars[ci] < n_done + 0.5 else Mod(opacity=0), "char")
    elif mode == "fill" and act.get("color"):
        # the active word fills from left to right
        draw_text(cv, lay, spec, ctx, lambda wi: Mod(color=parse_color((s["spoken"] or act).get("color", act["color"]))) if T >= words[owner[wi]].t1 else NEUTRAL, "word")
        if active in word_boxes and cur.t0 <= T < cur.t1:
            b = word_boxes[active]
            f = (T - cur.t0) / max(0.05, cur.t1 - cur.t0)
            cv.save()
            cv.clipRect(skia.Rect.MakeLTRB(b.left() - 2, b.top() - lay.size, b.left() + b.width() * f, b.bottom() + lay.size))
            on = spec.model_copy(update={"shadows": [], "glow": None, "box": None})
            draw_text(cv, lay, on, ctx, lambda wi: Mod(color=parse_color(act["color"])) if owner[wi] == active else Mod(opacity=0), "word")
            cv.restore()
    else:
        if act.get("glow") and since >= 0:
            g = spec.model_copy(update={"glow": Shadow(color=act["glow"], blur=lay.size * 0.5, dy=0), "shadows": [], "strokes": [], "box": None})
            draw_text(cv, lay, g, ctx, lambda wi: Mod() if owner[wi] == active else Mod(opacity=0), "word")
        draw_text(cv, lay, spec, ctx, mod_for, "word")
    if page_mod.blur > 0:
        cv.restore()
    if emoji:
        es = TextSpec(text=emoji, font=s["font"], size=lay.size * 1.25, max_width=None)
        el = layout_text(es, ctx)
        q = _enter({"type": "pop", "duration": 0.22}, T - pg.start)
        cv.save()
        cv.translate(lay.w / 2, -lay.size * 0.8)
        cv.scale(q.sx, q.sy)
        cv.translate(-el.w / 2, -el.h / 2)
        draw_text(cv, el, es, ctx)
        cv.restore()
    if page_mod.opacity < 1:
        cv.restore()
    a = r.done()
    if top:
        # keep the text block, not the emoji, centred on the anchor
        ext = np.zeros((math.ceil(top * k), a.shape[1], 4), np.uint8)
        a = np.vstack([a, ext])
        return a, lay.w, lay.h + 2 * top, pad
    return a, lay.w, lay.h, pad


def _case(s: str, case: str) -> str:
    return s.upper() if case == "upper" else s.lower() if case == "lower" else s[:1].upper() + s[1:] if case == "title" else s


def cues_for_export(doc: Project, seq: Sequence, c: Clip) -> list[tuple[float, float, str, str | None]]:
    pages, _ = pages_for(doc, seq, c)
    return [(p.start, p.end, " ".join(w.text for w in p.words), p.words[0].speaker) for p in pages]
