"""Finds private data in recordings and pictures and covers it."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from ..core import private as pv
from ..core.errors import UserError
from ..core.model import Asset, Cover
from ..render.covers import holds
from .registry import Job, P, Result, tool
from .tools_vision import RANGE

GROUPS = {"email": "email", "e-mail": "email", "mail": "email", "phone": "phone", "telephone": "phone", "card": "card", "iban": "iban", "bank": "iban", "id": "id", "cnp": "id", "cui": "id", "key": "key", "keys": "key", "token": "key", "password": "key", "address": "address", "name": "name", "names": "name", "face": "face", "faces": "face"}  # fmt: skip
SHOW = 8  # uncertain places in one answer


def many(v: Any) -> list[str]:
    return [str(q) for q in ([v] if isinstance(v, str) else v or [])]


def kinds(what: Any) -> list[str]:
    if what in (None, "", "all", ["all"]):
        return [k for k in pv.KINDS if k != "word"]
    got = [str(w).strip().lower() for w in ([what] if isinstance(what, str) else what)]
    bad = [w for w in got if w not in GROUPS]
    if bad:
        raise UserError(f"what: {', '.join(map(repr, bad))} is not a kind of private data", "Kinds: email, phone, card, iban, id (CNP, CUI, SSN, identity card), key (passwords, API keys, codes), address, name, faces. Anything else goes into words=[...]")
    return list(dict.fromkeys(GROUPS[w] for w in got))


@tool(
    "hide_private", "video,image,svg", "Find private data in a screen recording or screenshot and cover it: e-mail addresses, phone, card and bank numbers, CNP and CUI, keys and passwords, addresses, names, your own words, faces on request. For redaction, anonymising, GDPR",
    {
        "what": P(None, desc="Kinds to cover: email, phone, card, iban, id, key, address, name, faces; empty = all except faces"),
        "words": P(None, desc='More words to cover, such as a client\'s name: ["Acme", "Ana Pop"]; small reading errors and accents are forgiven'),
        "keep": P(None, desc="Words that stay visible although they look private, such as your own public address"),
        "faces": P(False, desc="Also cover faces"),
        "style": P("blur", options=["blur", "pixels", "bar", "text"], desc="blur, pixels, bar (in the colour of the page, so the text seems to be gone; or color), text (invented words of the same length)"),
        "color": P(None, desc="bar: a colour, for a visible black bar for example"),
        "add": P(None, desc='Places by hand: [{"box":[x0,y0,x1,y1],"t":3.2}] goes with the page it is on, {"box":[...],"start":2,"end":5} stays put. Shares of the picture'),
        "thorough": P(False, desc="Read every picture that changed, not only as many as needed to account for all (much slower)"),
        **RANGE,
    },
    returns="what was covered and when (never the text itself), the moments that are uncertain with a picture of each, and what it cost", category="privacy", cached=False, bare="the search itself; the pictures of uncertain places are painted before they are shown",
)  # fmt: skip
def hide_private(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_cover as cv
    from ._vision_private import reading

    t0 = time.monotonic()
    want = kinds(p["what"])
    faces = bool(p["faces"]) or "face" in want
    want = [k for k in want if k != "face"]
    words, keep = many(p["words"]), many(p["keep"])
    if any(len(pv.squash(w)) < 2 for w in words):
        raise UserError("words: one letter is not enough to look for")
    still = asset.kind != "video"
    given, keep = keep, [*keep, *(k for k in many(asset.private.get("keep")) if k not in keep and k.casefold() not in {w.casefold() for w in words})]  # some were named in an earlier search
    a, b = 0.0, None
    if not still:
        from ._vision_io import span

        a, b = span(asset, p)
    r, kept = reading(asset, a, b, lambda f, m: job.progress(0.8 * f, m), bool(p["thorough"]))
    job.progress(0.82, "looking for private data")
    places, doubts = cv.find(r, want, words, keep)
    ends = (a <= 0, b is None)
    covers = cv.store(places, r, p["style"], p["color"], still, ends)
    may = []
    if given:  # places covered before that may be seen from now on: what is private only without these words
        hide = [*words, *many(asset.private.get("words"))]
        all_, rest = (cv.store(cv.find(r, pv.KINDS, hide, k)[0], r, "blur", None, still, ends) for k in ([], given))
        left_ = [Cover(**c) for c in rest]
        may = [c["paths"] for c in all_ if not holds(left_, Cover(**c))]
    covers += [cv.by_hand(r, q, p["style"], p["color"], still, asset.duration) for q in p["add"] or []]
    if faces and asset.kind != "svg":
        covers += _faces(job, asset, p, still)
    cs = [Cover(**c) for c in covers]
    left = _reread(job, asset, r, cs, want, words, keep, still)
    doubts = left + doubts
    pics = _pictures(job, asset, cs, doubts[:SHOW], still) if doubts else []
    span_ = lambda c: (max(0.0, c.paths[0][0][0]), min(asset.duration, c.paths[-1][-1][0]))  # noqa: E731
    whole = [(q.kind, pv.squash(q.text)) for q in places]
    bits = {n for n, (k, w) in enumerate(whole) if any(k == k2 and len(w2) > len(w) and w in w2 for k2, w2 in whole)}  # pieces of a longer one, while it came in or went
    by: dict[str, list[str]] = {}
    for n, c in enumerate(cs):
        if n not in bits:
            u, v = span_(c)
            by.setdefault(c.what, []).append(" ".join([c.id, c.hint, *([] if still else [f"{u:.2f}-{v:.2f}s"]), *([] if c.sure else ["(perhaps)"])]).replace("  ", " "))
    d: dict[str, Any] = {
        "covered": {k: v[:20] + ([f"and {len(v) - 20} more"] if len(v) > 20 else []) for k, v in by.items()},
        "count": sum(map(len, by.values())),
        "uncertain": [{"n": i + 1, **({} if still else {"from": round(q.a, 2), "to": round(q.b, 2)}), "why": q.why, **({"looks_like": q.kind} if q.kind else {}), "box": [round(float(v), 3) for v in q.box]} for i, q in enumerate(doubts[:SHOW])],
        "cost": {**({} if still else {"pictures": len(r.times), "changed": r.moved}), "read": len(r.looks), "seconds": round(time.monotonic() - t0, 1), **({"note": "read before, kept"} if kept else {})},
    }  # fmt: skip
    if len(doubts) > SHOW:
        d["more_uncertain"] = len(doubts) - SHOW
    if doubts:
        d["look_at"] = "The numbered pictures show the uncertain places as they are now. Private? Run it again with words=[...] or add=[{\"box\":[...],\"t\":...}]. Harmless and covered? Run it again with keep=[...], or op cover remove=[id]."
    if _typed_on_screen(places, r) and any(q.kind == "key" for q in places):
        d["typed"] = "Something private was typed in the picture. If a keyboard on the screen lights up its keys, cover the keyboard with add."
    inside = _in_the_drawing(asset, want, words, keep) if asset.kind == "svg" else []
    if inside is None:
        d["not_searched"] = "The letters inside this drawing could not be read, so it may hold private text that a web page would show. Use a PNG of it, or look into the file yourself."
    elif inside:
        d["in_the_file"] = f"The drawing also holds private text as letters ({', '.join(inside)}). It is not drawn here, but a web page shows it and so does the file itself. Use a PNG of the drawing instead, or take the text out of it"
    if not cs:
        d["note"] = "This search found nothing private in the picture; the letters inside the file were not searched." if inside is None else "This search found nothing private."
    limits = {**{k: p[k] for k in ("what", "faces", "style", "color", "thorough") if p[k]}, **({"words": words} if words else {}), **({"keep": keep} if keep else {})}
    return Result(data=d, covers=[c.model_dump(mode="json") for c in cs], private={**limits, "range": [a, b if b is not None else asset.duration], "mtime": Path(asset.path).stat().st_mtime}, open=may, pictures=pics, use="Covers belong to the file: every clip of it shows them, below zooms, devices, cuts and speeds. op cover changes the look, removes or adds places. Look at the result with view.")


def _in_the_drawing(asset: Asset, want: list[str], words: list[str], keep: list[str]) -> list[str] | None:
    """Kinds of private text among the letters of an SVG file, which only browsers draw. None: it could not be searched, which is not the same as nothing found."""
    from ..render.shapes import svg_tree

    root = svg_tree(asset.path)
    if root is None:
        return None
    lines = [" ".join("".join(q.itertext()).split()) for q in root.iter() if isinstance(q.tag, str) and q.tag.rsplit("}", 1)[-1] in ("text", "title", "desc", "foreignObject")]
    stay = [pv.squash(k) for k in keep]
    hits = [(s[h.a : h.b], h.kind) for s in lines for h in [*pv.in_line(s, kinds=want)[0], *pv.given(s, words)]]
    return sorted({k for s, k in hits if not any(q and q in pv.squash(s) for q in stay)})


def _faces(job: Job, asset: Asset, p: dict[str, Any], still: bool) -> list[dict[str, Any]]:
    from .registry import check_params, get

    t = get("detect_faces")
    sub = Job(out=job.out, on_progress=lambda f, m: job.on_progress(0.82 + 0.1 * f, m), is_cancelled=job.is_cancelled, analysis=job.analysis)
    side = t.fn(sub, asset, check_params(t, {"small_faces": True} if still else {"start": p["start"], "end": p["end"], "identify": False})).sidecar
    style = "blur" if p["style"] == "text" else p["style"]
    out = []

    def grown(b: Any, k: float) -> list[float]:
        w, h = (b[2] - b[0]) * k, (b[3] - b[1]) * k
        return [round(float(v), 5) for v in (b[0] - w, b[1] - 1.5 * h, b[2] + w, b[3] + h)]

    for f in side["faces"]:
        if still:
            out.append({"what": "face", "style": style, "color": p["color"], "paths": [[[0.0, *grown(f["box"], 0.18)]]]})
            continue
        paths = []
        step = 1.0 / float(side.get("rate") or 12)
        ss = f["samples"]
        i = 0
        while i < len(ss):
            j = i
            while j + 1 < len(ss) and ss[j + 1]["t"] - ss[j]["t"] < 6 * step:
                j += 1
            keys = [[round(float(s["t"]), 4), *grown(s["box"], 0.25)] for s in ss[i : j + 1]]
            paths.append([[round(keys[0][0] - 2 * step, 4), *keys[0][1:]], *keys, [round(keys[-1][0] + 2 * step, 4), *keys[-1][1:]]])
            i = j + 1
        if paths:
            out.append({"what": "face", "style": style, "color": p["color"], "paths": paths})
    return out


def _typed_on_screen(places: list[Any], r: Any) -> bool:
    """Whether a private text grew letter by letter."""
    for q in places:
        near = [t for k in r.looks for t in k.texts if abs(t.box[0] - q.line.box[0]) < 0.01 and abs(t.box[1] - q.line.box[1]) < 0.01 and pv.squash(t.text) and pv.squash(q.text).startswith(pv.squash(t.text))]
        if len({len(pv.squash(t.text)) for t in near}) >= 3:
            return True
    return False


def _picture(asset: Asset, t: float, still: bool) -> np.ndarray:
    if still:
        from ._vision_util import shrink
        from .tools_vision import bgra8

        return np.ascontiguousarray(shrink(bgra8(asset)[0], 2560))
    from ._vision_io import Source

    src = Source(asset)
    return src.one(t, "bgra", src.fit(2560))


def _reread(job: Job, asset: Asset, r: Any, cs: list[Cover], want: list[str], words: list[str], keep: list[str], still: bool) -> list[Any]:
    """Reads a few covered pictures again. Whatever private text is still there comes back as a finding."""
    from ..render.covers import paint, places
    from ._vision_cover import Doubt
    from ._vision_private import recognise

    text = [c for c in cs if c.what != "face"]
    todo: list[tuple[int, float]] = []
    open_ = {c.id for c in text}
    while open_ and len(todo) < (1 if still else 4):
        best = max(r.looks, key=lambda k: sum(c.id in open_ for c in text if places(c, k.t)))
        got = {c.id for c in text if places(c, best.t)} & open_
        if not got:
            break
        open_ -= got
        todo.append((best.i, best.t))
    out = []
    for n, (_, t) in enumerate(todo):
        job.progress(0.93 + 0.05 * n / len(todo), "reading the covered pictures again")
        img = paint(_picture(asset, t, still), cs, t, bgr=True)
        texts = recognise(img)
        ls = [pv.Line(q.text, q.box) for q in texts]
        for i, h, maybe in pv.page(ls, r.size[0] / r.size[1], want, words, keep):
            box = texts[i].span(h.a, h.b)
            if maybe or not h.sure or any(min(b[2], box[2]) - max(b[0], box[0]) > 0.7 * (box[2] - box[0]) and min(b[3], box[3]) - max(b[1], box[1]) > 0.5 * (box[3] - box[1]) for c in cs for b in places(c, t)):
                continue  # invented words on a cover
            out.append(Doubt(t, t, box, "can still be read", t, h.kind))
    return out


def _pictures(job: Job, asset: Asset, cs: list[Cover], doubts: list[Any], still: bool) -> list[str]:
    import skia

    from ..render.covers import paint
    from ..server import visual as vis
    from ..server.engine import jpeg

    shots, names = [], []
    for n, q in enumerate(doubts):
        img = paint(_picture(asset, q.at, still), cs, q.at, bgr=True)[..., [2, 1, 0, 3]].copy()
        H, W = img.shape[:2]
        x0, y0, x1, y1 = q.box[0] * W, q.box[1] * H, q.box[2] * W, q.box[3] * H
        a = np.ascontiguousarray(img)
        cv = vis.canvas(a).getCanvas()
        u = max(2.0, min(W, H) / 300)
        cv.drawRect(skia.Rect.MakeLTRB(x0 - 2 * u, y0 - 2 * u, x1 + 2 * u, y1 + 2 * u), skia.Paint(Color=0xFFFF7A00, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=u))
        w = max(0.5 * W, min(W, 0.7 * H))  # one shape for all, wide enough to know the place again
        h = min(H, max(0.42 * w, y1 - y0 + 0.04 * H))
        if len(doubts) > 1:
            h = min(H, 0.42 * w)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        u0, v0 = int(min(max(0, cx - w / 2), max(0, W - w))), int(min(max(0, cy - h / 2), max(0, H - h)))
        shots.append(np.ascontiguousarray(a[v0 : int(min(H, v0 + h)), u0 : int(min(W, u0 + w))]))
        names.append(f"{n + 1}" + ("" if still else f"  at {q.at:.2f} s"))
    f = job.file("uncertain.jpg")
    with open(f, "wb") as out:
        out.write(jpeg(vis.sheet(shots, names, cols=2 if len(shots) > 1 else 1)))
    return [f]
