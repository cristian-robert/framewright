"""Covers private data in a picture."""

from __future__ import annotations

import numpy as np

from ..core.model import Cover
from .base import Pic, bgr8
from .schema import E, T, step


@step("hide_private", "retouch", "Find and cover private data in a screenshot or photo: e-mail addresses, phone, card and bank numbers, CNP and CUI, keys, addresses, names, your own words, faces (redact, anonymise)", {
    "what": T("list", desc="email, phone, card, iban, id, key, address, name, faces; empty = all except faces"), "words": T("list", desc="more words to cover, such as a client's name"), "keep": T("list", desc="words that stay visible"),
    "faces": T("bool", False), "boxes": T("list", desc="[[x0,y0,x1,y1], ...] also covered"), "style": E("blur", ["blur", "pixels", "bar", "text"], "bar: the colour of the page, or color; text: invented words"), "color": T("color"),
})  # fmt: skip
def hide_private(p: Pic, o: dict[str, object]) -> str:
    from ..ai import _vision_cover as cv
    from ..ai._vision_private import read_still
    from ..ai.tools_private import kinds
    from ..render.covers import paint

    want = kinds(o["what"])
    faces = bool(o["faces"]) or "face" in want
    want = [k for k in want if k != "face"]
    words, keep = ([str(w) for w in o[k] or []] for k in ("words", "keep"))  # type: ignore[attr-defined]
    style = str(o["style"])
    color = None if o["color"] is None else str(o["color"])
    img = np.dstack([bgr8(p.shown(p.a)), np.full((p.h, p.w), 255, np.uint8)])
    r = read_still(np.ascontiguousarray(img))
    places, doubts = cv.find(r, want, words, keep)
    cs = [Cover(**c) for c in cv.store(places, r, style, color, True)]
    for b in o["boxes"] or []:  # type: ignore[attr-defined]
        x0, y0, x1, y1 = p.box(b, "boxes")
        cs.append(Cover(**cv.by_hand(r, {"box": [x0 / p.w, y0 / p.h, x1 / p.w, y1 / p.h]}, style, color, True, 0.0)))
    if faces:
        from . import see

        for f in see.faces(p)[0]:
            x0, y0, x1, y1 = (float(v) for v in f.box)
            w, h = 0.18 * (x1 - x0), 0.18 * (y1 - y0)
            cs.append(Cover(what="face", style="blur" if style == "text" else style, color=color, paths=[[[0.0, (x0 - w) / p.w, (y0 - 1.5 * h) / p.h, (x1 + w) / p.w, (y1 + h) / p.h]]]))  # type: ignore[arg-type]
    if cs:
        p.a = paint(p.a, cs)
    p.covered = p.a.copy()
    n: dict[str, int] = {}
    for c in cs:
        n[c.what] = n.get(c.what, 0) + 1
    said = ", ".join(f"{v} {k}" for k, v in n.items()) or "nothing private found"
    if doubts:
        said += "; uncertain, look at: " + "; ".join(f"{q.why} at {[round(float(v), 2) for v in q.box]}" for q in doubts[:5])
    return f"covered: {said}" if cs else said

