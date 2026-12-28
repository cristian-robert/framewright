"""New words in the place of text that was burned into a video or photo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Asset, Clip
from ..core.retime import clip_time
from ..core.timecode import snap
from . import clips as cl
from .registry import Ed, op
from .smart import sidecar


def _picture(ed: Ed, c: Clip, a: Asset) -> tuple[float, float, float, bool]:
    """(canvas px per picture px, canvas x and y of the picture's corner, whether the clip moves on the canvas). Moving clips are taken as they
    would stand unmoved, and their text becomes a child of them."""
    W, H = ed.seq.width, ed.seq.height
    if isinstance(c.size, list) and c.size and isinstance(c.size[0], (int, float)):
        k = c.size[0] / a.width
    else:
        k = 1.0 if c.fit == "none" else (min if c.fit == "contain" else max)(W / a.width, H / a.height)
    t = c.transform
    still = all(isinstance(v, (int, float, str)) for v in (t.x, t.y, t.scale)) and t.rotation == 0
    if not still:
        return k, W / 2 - a.width * k / 2, H / 2 - a.height * k / 2, True

    def px(v: Any, whole: int) -> float:
        return float(v[:-1]) / 100 * whole if isinstance(v, str) else float(v)

    ax, ay = t.anchor if isinstance(t.anchor, list) else (0.5, 0.5)
    k *= float(t.scale)
    return k, px(t.x, W) - ax * a.width * k, px(t.y, H) - ay * a.height * k, False


def _wanted(texts: Any, every: list[dict[str, Any]], out: list[int]) -> dict[int, str]:
    """New words by number, from {number: words}, {old words: new words} or a list in order."""
    from ..ai.tools_vision import like, squash

    if texts is None:
        got = {q["n"]: q["translated"] for q in every if q["n"] in out and q.get("translated")}
        if len(got) < len(out):
            raise UserError("There are no new words yet", "Give texts={'1': 'new words', ...}, or run burned_text with to='ro' for an offline translation")
        return got
    if isinstance(texts, list):
        if len(texts) != len(out):
            raise UserError(f"{len(texts)} texts for {len(out)} places", f"Give one for each of {out}, or a dict by number")
        return dict(zip(out, map(str, texts), strict=True))
    got = {}
    for key, new in dict(texts).items():
        if str(key).strip().isdigit():
            n = int(key)
        else:
            near = max(every, key=lambda q: like(squash(q["text"]), squash(str(key))))
            if like(squash(near["text"]), squash(str(key))) < 0.75:
                raise UserError(f"No burned-in text {key!r}", "They are: " + "; ".join(f"{q['n']} {q['text'][:40]!r}" for q in every[:20]))
            n = near["n"]
        if n not in out:
            raise UserError(f"Text {n} is still in the picture", f"Run media_tool remove_text with items={sorted({*out, n})} first" if 1 <= n <= len(every) else f"burned_text found 1 to {len(every)}")
        got[n] = str(new)
    if missing := [n for n in out if n not in got]:
        old = "; ".join(f"{q['n']} {q['text'][:40]!r}" for q in every if q["n"] in missing)
        raise UserError(f"No new words for text {', '.join(map(str, missing))}, which was taken out of the picture ({old})", 'Give words for it, or "" to leave the place empty')
    return got


@op("text")
def replace_text(
    ed: Ed, clip: str | list[str] = "main", texts: dict[str, str] | list[str] | None = None, font: str | None = None, scale: float = 1.0, plate: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Put new words where burned-in text was: the clip shows the copy without the text, and the words come as ordinary text clips at the same
    place, time, size, weight, colour and alignment. First media_tool burned_text(asset) (to="ro" also translates offline), then media_tool
    remove_text(items=[...]). texts: {"1": "new words"} by number, {"old words": "new words"}, or a list in order; left out = the offline
    translation; "" leaves a place empty. Longer words wrap into one more line, then shrink. font: another family than the matched one; scale:
    1.1 is 10 % larger; plate="#RRGGBB" puts a plate under the words, which hides a background that could not be rebuilt."""
    done: list[dict[str, Any]] = []
    swapped: list[str] = []
    for _, c in ed.select(clip):
        if c.kind not in ("video", "image") or not c.asset:
            continue
        shown = ed.asset(c.asset)
        a = ed.asset(shown.derived_from) if shown.derived_from and "remove_text" in shown.tags else shown
        d, r = sidecar(ed, a.id, "burned_text"), sidecar(ed, a.id, "remove_text")
        if d is None:
            raise UserError(f"The text in {a.name} is not known yet", f"Run media_tool(tool='burned_text', asset='{a.id}'), then remove_text")
        clean = next((q for q in ed.doc.assets.values() if r and Path(q.path).resolve() == Path(r["path"]).resolve()), None)
        if r is None or clean is None:
            raise UserError(f"The text is still in the picture of {a.name}", f"Run media_tool(tool='remove_text', asset='{a.id}', params={{'items': [numbers]}})")
        out = [n for n in r["items"] if n not in r["left"]]
        words = _wanted(texts, d["texts"], out)
        k, x0, y0, moves = _picture(ed, c, a)
        if moves and c.transform.anchor != [0.5, 0.5]:
            ed.warn(f"{c.id} moves about a point other than its middle; check that the new words stay on it")
        c.asset = clean.id
        swapped.append(c.id)
        for q in d["texts"]:
            new = words.get(q["n"], "").strip()
            if not new:
                continue
            start, end = c.start, c.end
            if c.kind == "video":
                p, z = clip_time(c, max(q["start"], c.src_in)), clip_time(c, q["end"])
                if c.retime.reverse:
                    p, z = z, p
                p, z = 0.0 if p is None else p, c.duration if z is None else z
                start, end = snap(c.start + p, ed.fps), snap(c.start + z, ed.fps)
                if q["end"] <= c.src_in or end - start < 1.5 / ed.fps:
                    continue
            made = _set(ed, c, q, new, start, end, k, x0, y0, moves, font, scale, plate)
            done.append({"n": q["n"], "clip": made, "was": q["text"].replace("\\n", " / ")[:80], "now": new[:80], "at": round(start, 2)})
    if not swapped:
        raise UserError("No video or image clip there")
    ed.touched += [*swapped, *(q["clip"] for q in done)]
    if not done:
        ed.warn("None of the texts is on screen in this part, so no words were added")
    return {"clips": [q["clip"] for q in done], "picture": swapped, "texts": done}


def _set(ed: Ed, c: Clip, q: dict[str, Any], new: str, start: float, end: float, k: float, x0: float, y0: float, child: bool, font: str | None, scale: float, plate: str | None) -> str:
    look, W, H = q["look"], ed.seq.width, ed.seq.height
    lx, ly, lw, lh = look["layout"]
    align, n = q["align"], len(q["lines"])
    size = look["size"] * k * scale
    ax = {"left": 0.0, "center": 0.5, "right": 1.0}[align]
    x, y = x0 + (lx + ax * lw) * k, y0 + (ly + lh / 2) * k
    edge = min(0.05 * W, max(0.0, x0 + lx * k), max(0.0, W - x0 - (lx + lw) * k))  # not closer to the side than the old text was
    pad = [30 * k, 16 * k]
    if look["plate"]:
        b = look["plate"]["box"]
        pad = [max(4.0, ((b[2] - b[0]) - lw) / 2 * k), max(2.0, ((b[3] - b[1]) - lh) / 2 * k)]
    elif plate:
        pad = [0.42 * size, 0.2 * size]
    room = {"left": W - edge - x, "right": x - edge, "center": 2 * min(x - edge, W - edge - x)}[align] - (2 * pad[0] if look["plate"] or plate else 0)
    text: dict[str, Any] = {
        "text": new, "font": font or look["font"], "weight": look["weight"], "size": round(size, 1), "color": look["color"], "align": align, "max_width": round(max(room, 0.15 * W), 1), "fit": True, "max_lines": max(n, new.count("\n") + 1) + 1,
        "max_height": round(max(1.1, 0.96 * H / max(1.0, size)) * size, 1),
    }  # fmt: skip
    if look["line_height"]:
        text["line_height"] = look["line_height"]
    if look["spacing"] and not font:
        text["letter_spacing"] = look["spacing"]
    if look["upper"] and not new.isupper():
        text["case"] = "upper"
    if look["stroke"]:
        text["strokes"] = [{"color": look["stroke"]["color"], "width": round(look["stroke"]["width"] * k * scale, 1)}]
    elif look["shadow"]:
        text["shadows"] = [{"color": "#000000A0", "blur": round(0.14 * size, 1), "dy": round(0.04 * size, 1)}]
    if plate or look["plate"]:
        see = "" if plate else f"{round((look['plate']['alpha']) * 255):02X}"
        text["box"] = {"color": plate or look["plate"]["color"] + see, "pad_x": round(pad[0], 1), "pad_y": round(pad[1], 1), "radius": round((look["plate"]["radius"] if look["plate"] else 0.2 * look["size"]) * k, 1)}
    extra: dict[str, Any] = {}
    track = next((t for t, v in reversed(ed.doc.tracks_data.items()) if v.get("asset") == ed.asset(c.asset or "").derived_from and str(v.get("name", "")).endswith(f" text {q['n']}")), None) if q["moves"] else None
    inside = {} if c.view is None else {"inside": True, "zoom": 1.0 if child else float(c.transform.scale)}  # the picture zooms in its own window
    if track:  # the track is the middle of the old letters
        px = q["px"]
        mx, my = x0 + (px[0] + px[2]) / 2 * k, y0 + (px[1] + px[3]) / 2 * k
        extra["follow"] = {"track": track, "clip": c.id, "offset": [round(x - mx, 2), round(y - my, 2)], "scale": True, **inside}
        x, y = W / 2, H / 2
    elif inside:
        a = ed.asset(c.asset or "")
        extra["follow"] = {"clip": c.id, "point": [round((lx + ax * lw) / a.width, 5), round((ly + lh / 2) / a.height, 5)], **inside}
        x, y = W / 2, H / 2
    elif child:
        extra["parent"] = c.id
    ramp = [r for r in q["track"] if len(r) > 4]
    came = next((r[0] - ramp[0][0] for r in ramp if r[4] > 0.85), 0.0) if len(ramp) > 3 else 0.0
    went = next((ramp[-1][0] - r[0] for r in reversed(ramp) if r[4] > 0.85), 0.0) if len(ramp) > 3 else 0.0
    for key, t in (("anim_in", came), ("anim_out", went)):
        if 0.06 < t < 1.2 and not track:
            extra[key] = {"type": "fade", "duration": round(t + 1 / ed.fps, 3)}
    got = cl.add(ed, kind="text", text=text, at=start, duration=end - start, x=round(x, 2), y=round(y, 2), anchor=[ax, 0.5], name=f"Text {q['n']}", **extra)
    return str(got["clip"])
