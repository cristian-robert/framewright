"""A step-by-step guide from a recording: one still per step with the place marked, as Markdown and as a page to click through."""

from __future__ import annotations

import base64
import html
import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError

WORDS = {
    "en": {"touch": "Tap “{x}”.", "mouse": "Click “{x}”.", "spot_touch": "Tap here.", "spot_mouse": "Click here.", "type": "Type “{y}” into “{x}”.", "type_hidden": "Fill in “{x}”.", "press": "Press {x}.", "select": "Choose “{y}” under “{x}”.", "hover": "Point at “{x}”.", "end": "Done.", "back": "Back", "next": "Next"},
    "ro": {"touch": "Apasă pe „{x}”.", "mouse": "Dă clic pe „{x}”.", "spot_touch": "Apasă aici.", "spot_mouse": "Dă clic aici.", "type": "Scrie „{y}” în „{x}”.", "type_hidden": "Completează „{x}”.", "press": "Apasă tasta {x}.", "select": "Alege „{y}” la „{x}”.", "hover": "Mergi cu mouse-ul pe „{x}”.", "end": "Gata.", "back": "Înapoi", "next": "Înainte"},
}  # fmt: skip


def plan(log: dict[str, Any], length: float, lang: str, texts: dict[str, str], end: str | None) -> list[dict[str, Any]]:
    """The steps worth showing: [{t, text, box, x, y}]. Scrolling and waiting are not steps of their own, unless they have a note."""
    w = WORDS[lang]
    mouse = log.get("pointer") == "mouse"
    clicks = list(log.get("clicks", []))
    acts = sorted(log.get("actions", []), key=lambda a: a["t"])
    out: list[dict[str, Any]] = []

    def own(a: dict[str, Any], text: str) -> str:
        return texts.get(a.get("label") or "") or a.get("note") or text

    for i, a in enumerate(acts):
        c = next((c for c in clicks if abs(c["t"] - a["t"]) < 0.02), None) if a["do"] in ("tap", "select") else None
        name = (c or {}).get("name") or a.get("label") or ""
        if a["do"] in ("tap", "select"):
            text = w["select"].format(x=name, y=a["text"]) if a["do"] == "select" and a.get("text") else w["mouse" if mouse else "touch"].format(x=name) if name else w["spot_mouse" if mouse else "spot_touch"]
            out.append({"t": max(0.0, a["t"] - 0.06), "text": own(a, text), **_place(c)})
        elif a["do"] == "type":
            field = next((c for c in reversed(clicks) if c["t"] <= a["t"] and a["t"] - c["t"] < 4 and (c.get("label") or "") == (a.get("label") or "")), None)
            if field and out and abs(out[-1]["t"] - max(0.0, field["t"] - 0.06)) < 0.02:
                out.pop()  # tapping the field is part of typing into it
            name = (field or {}).get("name") or a.get("label") or ""
            later = acts[i + 1]["t"] if i + 1 < len(acts) else length
            text = w["type"].format(x=name, y=a["text"]) if a.get("text") else w["type_hidden"].format(x=name)
            out.append({"t": min(a["end"] + 0.12, max(a["end"], later - 0.05)), "text": own(a, text), **_place(field, whole=True)})
        elif a["do"] == "press" and a.get("label"):
            out.append({"t": max(0.0, a["t"] - 0.05), "text": own(a, w["press"].format(x=a["label"]))})
        elif a["do"] == "hover":
            out.append({"t": a["end"], "text": own(a, w["hover"].format(x=name))})
        elif a.get("note") or a.get("label") in texts:
            out.append({"t": a["end"], "text": own(a, "")})
    if not out:
        raise UserError("This recording has no steps to show", "The log has no taps or typing. For a Mac screen recording, click while it records; for other videos run media_tool detect_cursor")
    if end != "":
        out.append({"t": max(0.0, length - 0.1), "text": end or w["end"]})
    return out


def _place(c: dict[str, Any] | None, whole: bool = False) -> dict[str, Any]:
    if not c:
        return {}
    return {"box": c.get("box"), **({} if whole and c.get("box") else {"x": c["x"], "y": c["y"]})}


def mark(im: np.ndarray, step: dict[str, Any], color: str) -> np.ndarray:
    """The still with a frame around what was tapped and a ring where."""
    import skia

    from ..server.visual import canvas

    a = np.ascontiguousarray(im.copy())
    h, w = a.shape[:2]
    cv, u = canvas(a).getCanvas(), min(w, h) / 400
    ink = int("FF" + color.lstrip("#")[:6], 16)
    line = skia.Paint(Color=ink, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=3 * u)
    halo = skia.Paint(Color=0xE6FFFFFF, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=5.5 * u)
    if b := step.get("box"):
        r = skia.Rect.MakeLTRB(b[0] * w - 4 * u, b[1] * h - 4 * u, b[2] * w + 4 * u, b[3] * h + 4 * u)
        for p in (halo, line):
            cv.drawRoundRect(r, 9 * u, 9 * u, p)
    if "x" in step:
        x, y = step["x"] * w, step["y"] * h
        cv.drawCircle(x, y, 15 * u, skia.Paint(Color=(ink & 0xFFFFFF) | 0x50000000, AntiAlias=True))
        for p in (halo, line):
            cv.drawCircle(x, y, 15 * u, p)
    return a


def _jpeg(a: np.ndarray, quality: int = 86) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a[..., :3])).save(b, "JPEG", quality=quality, subsampling=0, optimize=True)
    return b.getvalue()


MARK = ".framewright-guide"  # says that a folder was made here and may be written again


def free(folder: Path) -> None:
    """A folder with anything in it that is not an earlier guide belongs to somebody else."""
    if folder.exists() and (not folder.is_dir() or (any(q.name != ".DS_Store" for q in folder.iterdir()) and not (folder / MARK).exists())):
        raise UserError(f"{folder} already has other files in it", "Give a new or empty folder as options.path")


def build(log: dict[str, Any], length: float, grab: Callable[[list[float], int], list[np.ndarray]], folder: Path, title: str, lang: str = "en", texts: dict[str, str] | None = None, color: str = "#FF3B30", end: str | None = None) -> dict[str, Any]:
    """Write guide.md, index.html and images/ into folder."""
    if lang not in WORDS:
        raise UserError(f"No built-in sentences for {lang!r}", f"There are {', '.join(WORDS)}. For another language use one of these and give every sentence yourself: options.texts={{label: sentence}}")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise UserError(f"color is #RRGGBB, got {color!r}")
    steps = plan(log, length, lang, texts or {}, end)
    w, h = log["size"]
    frames = grab([s["t"] for s in steps], min(w, 900 if h > w else 1600))
    free(folder)
    pics = folder / "images"
    pics.mkdir(parents=True, exist_ok=True)
    (folder / MARK).write_text("Made by Framewright; this folder may be written again.\n")
    for old in pics.glob("step-*.jpg"):  # an earlier version of this guide may have had more steps
        if re.fullmatch(r"step-\d{2,}\.jpg", old.name):
            old.unlink()
    md, pages = [f"# {title}", ""], []
    for i, (s, im) in enumerate(zip(steps, frames, strict=True), 1):
        f = pics / f"step-{i:02d}.jpg"
        f.write_bytes(_jpeg(mark(im, s, color)))
        md += [f"## {i}. {s['text']}", "", f"![{s['text'].replace(']', '')}](images/{f.name})", ""]
        box = s.get("box") or ([s["x"] - 0.03, s["y"] - 0.03 * w / h, s["x"] + 0.03, s["y"] + 0.03 * w / h] if "x" in s else None)
        pages.append({"text": s["text"], "image": "data:image/jpeg;base64," + base64.b64encode(_jpeg(im)).decode(), "box": box})
    (folder / "guide.md").write_text("\n".join(md))
    data = json.dumps(pages, ensure_ascii=False).replace("</", "<\\/")
    fill = {"lang": lang, "title": html.escape(title), "color": color, "w": str(w), "h": str(h), "back": WORDS[lang]["back"], "next": WORDS[lang]["next"], "steps": data}
    page = (Path(__file__).parent / "guide.html").read_text()
    (folder / "index.html").write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: fill[m.group(1)], page))
    return {"folder": str(folder), "page": str(folder / "index.html"), "markdown": str(folder / "guide.md"), "steps": [f"{i}. {s['text']}" for i, s in enumerate(steps, 1)]}
