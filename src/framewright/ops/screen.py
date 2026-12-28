"""Screen recordings that look directed: zooms to where things happen, a large smooth pointer, touch markers, text that can be read."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np

from ..core import timeline as tl
from ..core.errors import UserError
from ..core.hosts import SOUND
from ..core.model import Clip, Track, new_id
from ..core.retime import clip_time
from ..core.timecode import parse_time, snap
from ..media.shown import picture, shown
from . import _screen as sc
from . import clips as cl
from .clips import Ref
from .registry import Ed, new_clip, op

# outlines of the pointer in px at size 1, and where its tip is
ARROW = "M0 0 L0 17 L3.9 13.5 L6.4 19.4 L9.1 18.3 L6.6 12.5 L11.9 12.5 Z"
HAND = (
    "M5.6 1.7 C5.6 0.7 6.4 0 7.35 0 C8.3 0 9.1 0.7 9.1 1.7 L9.1 7.3 C9.4 6.8 9.9 6.5 10.5 6.5 C11.4 6.5 12 7 12.2 7.9 C12.5 7.5 13 7.3 13.5 7.3 C14.3 7.3 14.9 7.8 15.1 8.6 C15.4 8.3 15.8 8.2 16.2 8.2"
    " C17.1 8.2 17.8 8.9 17.8 9.8 L17.8 13.6 C17.8 17.6 15.6 20 11.9 20 C9.1 20 7.4 19 6 16.8 L1.7 10.9 C1.2 10.1 1.4 9.2 2.1 8.7 C2.8 8.3 3.7 8.5 4.2 9.1 L5.6 10.8 Z M9.1 7.3 L9.1 11 M12.2 7.9 L12.2 11.2 M15.1 8.6 L15.1 11.4"
)  # fmt: skip
BEAM = "M0.6 0.6 C2.6 0.6 3.6 1.2 3.6 3 L3.6 16 C3.6 17.8 2.6 18.4 0.6 18.4 M6.6 0.6 C4.6 0.6 3.6 1.2 3.6 3 M6.6 18.4 C4.6 18.4 3.6 17.8 3.6 16"
LOOKS = {"arrow": (ARROW, 11.9, 19.4, (0.0, 0.0)), "hand": (HAND, 17.8, 20.0, (7.35, 0.0)), "beam": (BEAM, 7.2, 19.0, (3.6, 9.5))}
TapStyle = Literal["press", "ring", "dot"]
LEAST = 1.18  # a smaller zoom only cuts the edges off
READ = 34.0  # px of a line of small text on a canvas with a short side of 1080: about 11 pt on a phone held in the hand
NAMES = ("Pointer", "Click", "Tap")


# --------------------------------------------------------------------------- how close


def _sharpest(ed: Ed, c: Clip, sharp: float) -> float:
    """The zoom at which one pixel of the recording fills ``sharp`` pixels of the canvas."""
    return max(1.0, sharp / max(1e-6, sc.at_rest(ed, c)[1]))


def _small_text(ed: Ed, c: Clip, t: float, area: sc.Box, share: tuple[float, float]) -> float | None:
    """Height (share of the picture) of the small text that is looked at around an area, or of the text in the element itself."""
    lines = sc.read(ed, c, t)
    x, y = (area[0] + area[2]) / 2, (area[1] + area[3]) / 2
    on = [b[3] - b[1] for ln in lines for b in [ln.box] if b[0] - 0.01 <= x <= b[2] + 0.01 and b[1] - 0.008 <= y <= b[3] + 0.008]
    if on:
        return min(on)
    near = sorted(b[3] - b[1] for ln in lines for b in [ln.box] if len(ln.text) > 2 and abs((b[0] + b[2]) / 2 - x) < 0.3 * min(1.0, share[0]) and abs((b[1] + b[3]) / 2 - y) < 0.3 * min(1.0, share[1]))
    return near[len(near) // 4] if near else None


def _stops(ed: Ed, c: Clip, touches: list[sc.Touch], zoom: float | Literal["auto"], hold: float, text: float, sharp: float) -> tuple[list[sc.Stop], dict[str, Any]]:
    """Close views for taps: near ones and quick ones share a view, each no closer than its elements, its text and the recording's pixels allow."""
    if not touches or (zoom != "auto" and zoom <= 1.01):
        return [], {}
    share, rest = sc.seen_share(ed, c), sc.seen_box(ed, c)
    high = sc.at_rest(ed, c)[0]
    unit = min(ed.seq.width, ed.seq.height) / 1080
    limit = _sharpest(ed, c, sharp)
    wish, limited = [], False
    for q in touches:
        if zoom != "auto":
            wish.append(float(zoom))
            continue
        h = _small_text(ed, c, max(0.0, q.t - 0.15), q.area(), share)
        z = min(3.0, max(1.3, text * unit / (h * high) if h else 1.7))
        limited |= z > limit * 1.02
        wish.append(min(z, limit))

    def union(g: list[int]) -> sc.Box:
        bs = [touches[i].area() for i in g]
        return min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)

    def fit(g: list[int]) -> float:
        b = union(g)
        z = min(wish[i] for i in g)
        return min(z, max(1.0, min(0.8 * min(1.0, share[0]) / max(0.01, b[2] - b[0]), 0.8 * min(1.0, share[1]) / max(0.01, b[3] - b[1]))))

    groups: list[list[int]] = []
    for i, q in enumerate(touches):
        if groups:
            g = groups[-1]
            wait = q.t - max(touches[g[-1]].t, touches[g[-1]].until)
            # soon after each other and near each other, or too soon after each other to go anywhere
            if wait < max(1.6, hold) + 1.6 and (wait < 0.6 or fit([*g, i]) > 0.86 * min(wish[k] for k in [*g, i])):
                g.append(i)
                continue
        groups.append([i])
    out: list[sc.Stop] = []
    pages = sc.turns(ed, c)
    for g in groups:
        z, b = fit(g), union(g)
        hidden = (b[0] < rest[0] + 0.02 or b[1] < rest[1] + 0.02 or b[2] > rest[2] - 0.02 or b[3] > rest[3] - 0.02) and min(share) < 0.999
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if zoom == "auto":  # the element, with as much of the text around it as can be shown without cutting lines
            z, x, y = sc.closest(sc.read(ed, c, max(0.0, touches[g[0]].t - 0.15)), z, share, 0.55, b)
        t = touches[g[0]].t
        if z < (LEAST if zoom == "auto" else 1.05) and not hidden:  # seen best in the whole picture, which must be back by then
            while out and out[-1].t1 > t - sc.SETTLE - sc.TRAVEL:
                out[-1].t1 = t - sc.SETTLE - sc.TRAVEL
                if out[-1].t1 > out[-1].t0 + 0.4:
                    break
                out.pop()
            continue
        last = max(touches[i].t for i in g)
        end, leave = max(last, *(touches[i].until for i in g)) + max(0.2, hold), sc.TRAVEL
        new = next((p for p in pages if last - 0.05 < p < end), None)
        if new is not None:  # another page came up: the place looked at is gone
            end, leave = max(new, last + 0.15), 0.55
        out.append(sc.Stop(t, min(c.duration, end), round(z, 3), x, y, leave))
    note = {}
    if zoom == "auto" and limited:
        note["zoom_limited_to"] = round(limit, 2)
    return out, note


def _limit_note(ed: Ed, c: Clip, limit: float) -> str:
    return f"The recording has too few pixels to go closer than {limit:.2f}x and stay sharp ({c.id}); a recording at twice the size, or sharp=1.5, allows more"


# --------------------------------------------------------------------------- markers


def _until(ed: Ed, tr: Track, c: Clip) -> float:
    """The end of a shot, or of the clip after it when that goes on with the same picture: the other half of a split, a held last frame."""
    n = tl.next_clip(tr, c, ed.fps)
    same = n is not None and n.asset == c.asset and n.transition_in is None and abs(tl.source_range(n)[0] - tl.source_range(c)[1]) < 0.12 and cl.picture_box(ed, n) == cl.picture_box(ed, c)
    return n.end if n is not None and same else c.end


def _over(ed: Ed, tr: Track, c: Clip, start: float, dur: float, name: str, follow: dict[str, Any], **kw: Any) -> str:
    """An overlay on the picture of a clip, never longer than the shot."""
    a = snap(max(c.start, start), ed.fps)
    b = min(_until(ed, tr, c), snap(start + dur, ed.fps))
    q = new_clip(start=a, duration=max(1 / ed.fps, round(b - a, 6)), name=name, group=c.group, follow={"clip": c.id, "inside": True, **follow}, **kw)
    host = tl.free_track(ed.seq, q.start, q.end, "shape", ed.seq.tracks.index(tr) + 1)
    ed.put(host, q, "error")
    return q.id


def _marker(ed: Ed, tr: Track, c: Clip, q: sc.Touch, style: str, color: str | None, size: float) -> str:
    """One tap: something comes down on the element, touches it at the given moment, and lets go."""
    unit = min(ed.seq.width, ed.seq.height) / 1080
    _, _, pw, ph = cl.picture_box(ed, c)
    d = max(48 * unit, min(130 * unit, 0.135 * min(pw, ph))) * size
    lead = {"press": 0.14, "ring": 0.0, "dot": 0.30}[style]
    at = c.start + q.t
    start = max(c.start, snap(at - lead, ed.fps))
    k = round(at - start, 4)  # the moment of contact in the marker's own time
    if style == "ring":
        col = color or "#FFFFFF"
        look: dict[str, Any] = {"fill": None, "stroke": col, "stroke_width": round(0.085 * d, 2), "shadows": [{"color": "#00000073", "blur": round(0.2 * d, 1), "dx": 0, "dy": 0}]}
        scale = [[k, 0.3, "out_cubic"], [k + 0.42, 1.55]]
        fade = [[k, 1, "linear"], [k + 0.16, 1, "in_quad"], [k + 0.46, 0]]
        dur = k + 0.5
    elif style == "dot":
        col = color or "#1A1B20"
        look = {"fill": _faded(col, 0.55), "stroke": "#FFFFFFE6", "stroke_width": round(0.055 * d, 2), "shadows": [{"color": "#00000059", "blur": round(0.22 * d, 1), "dx": 0, "dy": round(0.06 * d, 1)}]}
        scale = [[0, 1.25, "out_cubic"], [max(0.01, k - 0.09), 1.0, "in_quad"], [k, 0.74, "linear"], [k + 0.09, 0.74, "out_back"], [k + 0.27, 1.0]]
        fade = [[0, 0, "out_quad"], [max(0.01, min(0.12, k * 0.5)), 1, "linear"], [k + 0.3, 1, "in_quad"], [k + 0.5, 0]]
        dur = k + 0.54
    else:
        col = color or "#1A1B20"
        look = {"fill": _faded(col, 0.34), "stroke": "#FFFFFFF2", "stroke_width": round(0.05 * d, 2), "shadows": [{"color": "#0000004D", "blur": round(0.25 * d, 1), "dx": 0, "dy": 0}]}
        scale = [[0, 1.35, "in_out_sine"], [k, 0.88, "linear"], [k + 0.1, 0.88, "out_cubic"], [k + 0.44, 1.5]]
        fade = [[0, 0 if k > 0.02 else 1, "out_quad"], [max(0.01, k * 0.8), 1, "linear"], [k + 0.12, 1, "in_out_sine"], [k + 0.44, 0]]
        dur = k + 0.48
    gone = next((t for t in sc.turns(ed, c) if q.t - 0.02 < t < q.t + 0.5), None)
    if gone is not None:  # the tap opened another page: nothing is pressed there any more
        last = max(k + 0.1, at + gone - q.t - start + 0.1)
        squeeze = min(1.0, (last - k) / max(1e-6, max(p[0] for p in fade) - k))
        scale, fade = ([[p[0] if p[0] <= k else k + (p[0] - k) * squeeze, *p[1:]] for p in ks] for ks in (scale, fade))
        dur = last + 1 / ed.fps
    key = lambda ks: {"kf": [{"t": round(p[0], 4), "v": p[1], **({"ease": p[2]} if len(p) > 2 else {})} for p in sorted(ks, key=lambda p: p[0])]}
    return _over(ed, tr, c, start, dur, "Tap", {"point": [round(q.x, 5), round(q.y, 5)], **({"box": [round(v, 5) for v in q.box]} if q.box else {})}, kind="shape", shape={"shape": "ellipse", "w": round(d, 1), "h": round(d, 1), **look}, transform={"scale": key(scale)}, opacity=key(fade))


def _faded(col: str, a: float) -> str:
    from ..core.color import parse_color, to_hex

    r, g, b, a0 = parse_color(col)
    return to_hex((r, g, b, a0 * a))


def _wipe(ed: Ed, c: Clip, names: tuple[str, ...]) -> int:
    """Remove what these operations drew on a clip before, and its sounds."""
    n = 0
    for t2 in ed.seq.tracks:
        keep = [q for q in t2.clips if not ((q.name in names and (q.follow or {}).get("clip") == c.id) or q.note == SOUND + c.id)]
        n += len(t2.clips) - len(keep)
        t2.clips = keep
    return n


def _sounds(ed: Ed, c: Clip, name: str, ts: list[float], gain: float) -> int:
    from .smart import sound

    r = sound(ed, name, [c.start + t for t in ts], gain_db=gain)
    for cid in r["clips"]:
        ed.find(cid)[1].note = SOUND + c.id
    return len(r["clips"])


def _on_screen(ed: Ed, c: Clip, text: str, t: float | None) -> tuple[float, sc.Box]:
    """Where a label stands at a clip time; without a time, just before it goes away, which is when a button was pressed."""
    if t is not None:
        hit = sc.find_text(sc.read(ed, c, t), text)
        if hit is None:
            have = ", ".join(ln.text for ln in sc.read(ed, c, t)[:20])
            raise UserError(f"{text!r} is not on screen at {t:.2f}s of {c.id}", f"Text there: {have[:400] or 'none that can be read'}")
        return t, hit[1]
    n = min(24, max(3, round(c.duration / 0.5)))
    ts = [c.duration * (i + 0.5) / n for i in range(n)]
    got = [sc.find_text(sc.read(ed, c, q), text) for q in ts]
    last = max((i for i, g in enumerate(got) if g), default=None)
    if last is None:
        raise UserError(f"{text!r} is never on screen in {c.id}", "Give the text as it stands there, or a place: [t, x, y]")
    hit = got[last]
    if last == n - 1:
        assert hit
        return ts[last], hit[1]
    lo, hi = ts[last], ts[last + 1]
    while hi - lo > 1.5 / ed.fps:
        mid = (lo + hi) / 2
        g = sc.find_text(sc.read(ed, c, mid), text)
        if g:
            lo, hit = mid, g
        else:
            hi = mid
    assert hit
    return max(0.0, lo - 0.08), hit[1]


def _touches(ed: Ed, c: Clip, at: list[Any] | None, time: str) -> tuple[list[sc.Touch], str]:
    """Taps as the caller gave them, or all of the recording log."""
    known = sc.happened(ed, c)
    if at is None:
        if not known.source or known.source == sc.MARKED:
            raise UserError(f"Nothing is known about taps in {c.id}", 'Give them: at=[[t, x, y], ...] with x, y in 0..1 of the recording, {"text": "Buy now", "t": 2.1}, or the label of an element. For a recording with a mouse run media_tool detect_cursor')
        return known.touches, known.source
    out: list[sc.Touch] = []

    def clock(v: Any) -> float:
        t = float(parse_time(v, ed.fps, c.duration))
        got = clip_time(c, t) if time == "source" else t
        if got is None or not -1e-6 <= got <= c.duration + 1e-6:
            raise UserError(f"{t:.2f}s is not part of {c.id}", f"The clip shows source {tl.source_range(c)[0]:.2f}-{tl.source_range(c)[1]:.2f}s and is {c.duration:.2f}s long; time says whether t counts in the clip or in the source")
        return max(0.0, got)

    for q in at:
        if isinstance(q, str):
            q = {"label": q}
        if isinstance(q, (list, tuple)):
            if len(q) == 2 and isinstance(q[1], str):
                q = {"t": q[0], "text": q[1]}
            elif len(q) == 3:
                q = {"t": q[0], "x": q[1], "y": q[2]}
            else:
                raise UserError(f"Tap {q!r} is not understood", 'Use [t, x, y], [t, "text"], "label", or {"text": "...", "t": 2.1}')
        if "x" in q and "y" in q and "t" in q:
            x, y = float(q["x"]), float(q["y"])
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise UserError(f"Tap at x={x:g}, y={y:g}: both are shares of the recording's width and height, 0..1")
            out.append(sc.Touch(clock(q["t"]), x, y, label=str(q.get("label", ""))))
            continue
        name = str(q.get("label") or q.get("text") or "")
        if not name:
            raise UserError(f"Tap {q!r} is not understood", 'Use [t, x, y], [t, "text"], "label", or {"text": "...", "t": 2.1}')
        if "text" not in q and "t" not in q and (hit := sc.by_label(ed, c, name, int(q["nth"]) if "nth" in q else None)):
            out.append(hit)
            continue
        t, b = _on_screen(ed, c, name, clock(q["t"]) if "t" in q else None)
        out.append(sc.Touch(t, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b, name))
    return sorted(out, key=lambda k: k.t), "given"


# --------------------------------------------------------------------------- operations


@op("screens")
def taps(ed: Ed, clip: str = "main", at: list[Any] | None = None, style: TapStyle = "press", color: str | None = None, size: float = 1.0, sound: bool = False, time: Literal["clip", "source"] = "clip", add: bool = False) -> dict[str, Any]:
    """Show where a touch screen is tapped. at: [[t, x, y], ...] with t in clip seconds (time="source": seconds of the recording) and x, y in
    0..1 of the recording; or labels from the recording log ("Publish"), or text found on screen: [t, "Buy now"], {"text":"Buy now"} (without t:
    the moment before it goes away). Without at: every tap in the log. style: press (soft), ring, dot (a finger). They stay on their element while
    the picture zooms or its device moves, and hide while it is out of view. sound adds a soft tap. Calling it again replaces the markers; add=true keeps them."""
    tr, c = ed.find(clip)
    if c.kind not in ("video", "image", "html", "sequence"):
        raise UserError(f"{c.id} is a {c.kind} clip, not a recording")
    ts, source = _touches(ed, c, at, time)
    if not add:
        _wipe(ed, c, ("Tap",))
    made = [_marker(ed, tr, c, q, style, color, size) for q in ts]
    n = _sounds(ed, c, "tap", [q.t for q in ts], -10) if sound and ts else 0
    ed.touched += [c.id, *made]
    return {"clip": c.id, "taps": [{"at": round(q.t, 2), "x": round(q.x, 3), "y": round(q.y, 3), **({"label": q.label} if q.label else {})} for q in ts[:20]], "from": source, "added": made, **({"sounds": n} if n else {})}


@op("screens")
def screen_polish(
    ed: Ed, clip: str = "main", zoom: float | Literal["auto"] = "auto", cursor: str = "arrow", cursor_size: float | None = None, smooth: float = 0.6, rings: bool = True, click_sound: bool = False, color: str | None = None,
    hold: float = 2.0, frame: bool | Literal["phone", "tablet", "laptop", "browser", "window", "auto"] = False, tap: TapStyle = "press", text: float = READ, sharp: float = 1.0, cursor_color: str | None = None, links: bool = True,
) -> dict[str, Any]:  # fmt: skip
    """Make a screen recording easy to follow: glide in to the places that are clicked or tapped and back out, mark every click, and for a mouse
    draw a larger, steadier pointer in place of the recorded one. Clicks come from the recording log when there is one, else from media_tool
    detect_cursor (run it first; it also makes the copy without a pointer that is used here). Touch recordings get tap markers (style tap) and no pointer.
    zoom "auto": as close as small text needs to be read on a phone (text: its height in px on a 1080 canvas), never beyond the recording's own
    pixels (sharp=1.5 allows more); a number sets it, 1 leaves the framing alone. hold: seconds to stay close after a click. smooth 0-1 calms the
    pointer. cursor: arrow, dot, none (keeps the recorded one) or a picture of your own (an image asset, its topmost point is the tip); over buttons and
    links the log knows the arrow becomes a hand, over a field that is typed in a text bar (links=false: always the arrow). Size and colours come from
    the brand kit when it has them: project_history(action="brand", value={"colors":[...], "cursor":{"image":"a_1","size":2.4,"color":"#111111"}}). frame puts it in a device first (op device). A clip in a window or device zooms inside it.
    Run it after cutting: it works on the part the clip shows. Running it again replaces the earlier result."""
    tr, c = ed.find(clip)
    if c.kind != "video" or not c.asset:
        raise UserError(f"{c.id} is not a video clip", "A recording inside a nested sequence is polished there, with sequence=")
    own = ed.doc.brand.get("cursor")
    own = own if isinstance(own, dict) else {}
    if cursor == "arrow" and own.get("image"):
        cursor = str(own["image"])
    picture = None if cursor in ("arrow", "dot", "none") else _picture(ed, cursor)
    cursor_size = float(cursor_size if cursor_size is not None else own.get("size") or 2.2)
    if not 0.5 <= cursor_size <= 8:
        raise UserError(f"cursor_size {cursor_size:g} is not usable", "2.2 is usual; 1 is the size of a real pointer, 4 is very large")
    src = ed.doc.asset(c.asset)
    if src.derived_from and "detect_cursor" in src.tags:
        c.asset = src.derived_from  # polished before: start again from the recording
    owner = c.asset
    log = sc.happened(ed, c)
    touch = log.pointer == "touch"
    tid = next((k for k, v in reversed(ed.doc.tracks_data.items()) if v.get("asset") == owner and str(v.get("name", "")).endswith(" pointer")), None)
    if not log.source or (not touch and tid is None and cursor != "none"):
        raise UserError(f"The pointer of {c.asset} is not known yet", f"Run media_tool(tool='detect_cursor', asset='{c.asset}'); for a phone or tablet say where it was tapped with op taps, then run this again")
    given = log.source == sc.MARKED  # markers put there by hand stay as they are
    before = _wipe(ed, c, NAMES[:2] if given else NAMES)
    framed: dict[str, Any] = {}
    if sc.calm(ed, c) and not before:
        ed.warn(f"Earlier zooms on {c.id} were replaced")
    if frame is not False and frame is not None:
        from .devices import device

        kind: Any = ("phone" if touch else "window") if frame is True else frame
        framed = device(ed, c.id, type=kind)["devices"][0]
    at = log.touches
    calm = _steady(ed, owner, tid, smooth) if tid is not None and not touch else None
    bare = next((a for a in ed.doc.assets.values() if a.derived_from == owner and "detect_cursor" in a.tags), None)
    pointer = cursor != "none" and not touch and calm is not None
    if pointer and bare is not None:
        c.asset = bare.id
    cropped = min(sc.seen_share(ed, c)) < 0.98 and not cl.in_window(ed, c)
    stops, note = _stops(ed, c, sc.attention(ed, c)[0] if cropped else at, zoom, hold, text, sharp)  # what is typed must not fall outside either
    if cropped and all(s.zoom < 1.1 for s in stops):
        sc.keep_in_view(ed, c)
        stops = []
    else:
        sc.glide(ed, c, sc.route(stops, c.duration, stay=cropped))
    made: list[str] = []
    unit = min(ed.seq.width, ed.seq.height) / 1080
    base = float(cl.resting(c.transform.scale, 1.0)) * (float(cl.resting(c.view.zoom, 1.0)) if c.view else 1.0)
    if given:
        pass
    elif touch and rings:
        made += [_marker(ed, tr, c, q, tap, color, 1.0) for q in at]
    elif rings:
        ring = color or sc.accent(ed) or "#FFD60A"
        s = 74 * unit * cursor_size * min(1.0, _reach(ed, c))
        for q in at:
            made.append(_over(ed, tr, c, c.start + q.t - 0.03, 0.5, "Click", {"point": [round(q.x, 5), round(q.y, 5)], "zoom": base}, kind="shape", shape={"shape": "ellipse", "w": round(s, 1), "h": round(s, 1), "fill": None, "stroke": ring, "stroke_width": round(s * 0.047, 2)},
                              transform={"scale": {"kf": [{"t": 0, "v": 0.25, "ease": "out_cubic"}, {"t": 0.45, "v": 1.25}]}}, opacity={"kf": [{"t": 0, "v": 1, "ease": "in_quad"}, {"t": 0.48, "v": 0}]}))  # fmt: skip
    if pointer and calm is not None:
        fill = cursor_color or own.get("color") or ("#000000" if cursor != "dot" else color or sc.accent(ed) or "#FFD60A")
        made += _pointer(ed, tr, c, calm, picture or cursor, unit * cursor_size * min(1.0, _reach(ed, c)), fill, base, at if links and cursor == "arrow" else [])
    sounds = _sounds(ed, c, "tap" if touch else "mouse_click", [q.t for q in at], -10 if touch else -14) if click_sound and at else 0
    ed.touched += [c.id, *made]
    if pointer and bare is None and log.source != "recording log":
        ed.warn("The recorded pointer is still in the picture and may show beside the new one; run media_tool detect_cursor again to get a copy without it")
    if "zoom_limited_to" in note:
        ed.warn(_limit_note(ed, c, note["zoom_limited_to"]))
    elif zoom != "auto" and stops and max(s.zoom for s in stops) > 1.3 * _sharpest(ed, c, sharp):
        ed.warn(f"At this zoom {c.id} shows {max(s.zoom for s in stops) * sc.at_rest(ed, c)[1]:.1f} canvas pixels for every pixel of the recording and will look soft; zoom='auto' stays sharp")
    return {
        "clip": c.id, "from": log.source, "clicks": len(at), "zooms": len(stops), **({"closest": max(s.zoom for s in stops)} if stops else {}), "added": made[:12], **({"click_sounds": sounds} if sounds else {}), **({"device": framed} if framed else {}),
        **({} if at else {"note": "No clicks were found in this part, so there is nothing to zoom to; op readable goes to the text instead"}),
    }  # fmt: skip


def _reach(ed: Ed, c: Clip) -> float:
    """How large the recording shows, against a desktop that fills a wide canvas: a pointer on a small picture is small."""
    return max(0.4, max(cl.picture_box(ed, c)[2:]) / (min(ed.seq.width, ed.seq.height) * 16 / 9))


def _steady(ed: Ed, owner: str, tid: str, smooth: float) -> str:
    """The pointer's way on an even grid with a gentle blur, pinned to its true place at every click. Returns the new motion track."""
    raw = ed.doc.tracks_data[tid]
    t, x, y = (np.asarray(raw[k], float) for k in ("t", "x", "y"))
    if len(t) < 2:
        raise UserError("No moving pointer was found in this recording")
    grid = np.arange(t[0], t[-1] + 1e-9, 1 / 60)
    gx, gy = np.interp(grid, t, x), np.interp(grid, t, y)
    s = 0.02 + 0.16 * min(1.0, max(0.0, smooth))
    k = np.exp(-0.5 * (np.arange(-int(4 * s * 60), int(4 * s * 60) + 1) / 60 / s) ** 2)
    k /= k.sum()
    sx, sy = (np.convolve(np.pad(g, len(k) // 2, mode="edge"), k, "valid") for g in (gx, gy))
    d = sc.recorded(ed, owner) or sc.sidecar(ed, owner, "detect_cursor") or {}
    for q in d.get("clicks", []):
        ht = float(q["t"])
        w = np.exp(-0.5 * ((grid - ht) / 0.12) ** 2)
        i = int(np.argmin(np.abs(grid - ht)))
        sx, sy = sx + (float(q["x"]) - sx[i]) * w, sy + (float(q["y"]) - sy[i]) * w
    for old in [m for m, v in ed.doc.tracks_data.items() if v.get("name") == "pointer, steadied" and v.get("asset") == owner]:
        if not any((q.follow or {}).get("track") == old for s2 in ed.doc.sequences.values() for t2 in s2.tracks for q in t2.clips):
            del ed.doc.tracks_data[old]
    calm = new_id("mt")
    ed.doc.tracks_data[calm] = {"name": "pointer, steadied", "asset": owner, "t": [round(float(q), 4) for q in grid], "x": [round(float(q), 5) for q in sx], "y": [round(float(q), 5) for q in sy]}
    return calm


def _picture(ed: Ed, ref: str) -> tuple[str, float, tuple[float, float]]:
    """A picture used as the pointer: asset, width per height, and its tip, the topmost point that is not transparent."""
    known = ed.doc.assets.get(ref) or next((a for a in ed.doc.assets.values() if a.name == ref), None)
    if known is None:
        raise UserError(f"cursor {ref!r} is neither arrow, dot, none nor a picture of this project", "Import the picture first (media_import) and give its asset id")
    if known.kind != "image":
        raise UserError(f"{known.id} is {known.kind}, and a pointer needs a picture", "A PNG with a transparent background works best")
    al = picture(shown(ed.doc, known), 256)[..., 3] > 0.3
    ys, xs = np.nonzero(al)
    if not len(ys):
        raise UserError(f"{known.name} is empty")
    top = int(ys.min())
    row = xs[ys <= top + max(1, al.shape[0] // 60)]
    return known.id, known.width / max(1, known.height), (float(row.mean()) / al.shape[1], top / al.shape[0]) if not al.all() else (0.0, 0.0)


def _over_links(ed: Ed, c: Clip, calm: str, touches: list[sc.Touch], a: float, b: float) -> list[tuple[float, float, str]]:
    """The pointer's shape over time: a hand while it is on a button that is clicked, a text bar on a field that is typed in, else an arrow. Clip seconds."""
    d = ed.doc.tracks_data[calm]
    t = [clip_time(c, float(q)) for q in d["t"]]
    ok = [i for i, q in enumerate(t) if q is not None and a <= q <= b]
    marks: list[tuple[float, float, str]] = []
    for q in touches:
        if q.box is None or not ok:
            continue
        x0, y0, x1, y1 = q.box
        inside = lambda i, q=(x0, y0, x1, y1): q[0] <= d["x"][i] <= q[2] and q[1] <= d["y"][i] <= q[3]  # noqa: E731
        k = min(range(len(ok)), key=lambda n: abs(t[ok[n]] - q.t))  # type: ignore[operator]
        if not inside(ok[k]):
            continue
        u = v = k
        while u > 0 and inside(ok[u - 1]) and q.t - t[ok[u - 1]] < 3:  # type: ignore[operator]
            u -= 1
        while v + 1 < len(ok) and inside(ok[v + 1]):
            v += 1
        end = float(t[ok[v]])  # type: ignore[arg-type]
        page = next((p for p in sc.turns(ed, c) if q.t < p < end), None)  # the button went away with its page
        marks.append((float(t[ok[u]]), min(end, page if page is not None else end), "beam" if q.until > q.t + 0.05 else "hand"))  # type: ignore[arg-type]
    out: list[tuple[float, float, str]] = []
    at = a
    for u, v, kind in sorted(marks):
        u, v = max(at, snap(u, ed.fps)), min(b, snap(v, ed.fps))
        if v - u < 0.1:
            continue
        if u - at > 0.5 / ed.fps:
            out.append((at, u, "arrow"))
        out.append((u, v, kind))
        at = v
    if b - at > 0.5 / ed.fps:
        out.append((at, b, "arrow"))
    return out


def _pointer(ed: Ed, tr: Track, c: Clip, calm: str, cursor: str | tuple[str, float, tuple[float, float]], unit: float, fill: str, base: float, touches: list[sc.Touch]) -> list[str]:
    grid = ed.doc.tracks_data[calm]["t"]
    first, last = clip_time(c, float(grid[0])), clip_time(c, float(grid[-1]))
    a, b = max(0.0, first if first is not None else 0.0), min(c.duration, last if last is not None else c.duration)
    if b - a <= 0.05:
        return []
    follow = {"track": calm, "zoom": base}
    if isinstance(cursor, tuple):
        aid, ratio, tip = cursor
        h = 30 * unit
        return [_over(ed, tr, c, c.start + a, b - a, "Pointer", follow, kind="image", asset=aid, size=[round(h * ratio, 1), round(h, 1)], transform={"anchor": [round(tip[0], 4), round(tip[1], 4)]})]
    if cursor == "dot":
        shape: dict[str, Any] = {"shape": "ellipse", "w": 24 * unit, "h": 24 * unit, "fill": fill + "CC" if len(fill) == 7 else fill, "stroke": "#FFFFFF", "stroke_width": 2 * unit}
        return [_over(ed, tr, c, c.start + a, b - a, "Pointer", follow, kind="shape", shape=shape, transform={"anchor": [0.5, 0.5]})]
    out = []
    for u, v, kind in _over_links(ed, c, calm, touches, a, b) if touches else [(a, b, "arrow")]:
        d, w, h, tip = LOOKS[kind]
        k = 1.55 * unit
        scaled = re.sub(r"-?\d+(?:\.\d+)?", lambda m: f"{float(m.group()) * k:.2f}", d)
        look = {"fill": None, "stroke": "#000000" if kind == "beam" else fill, "stroke_width": 1.5 * unit} if kind == "beam" else {"fill": fill, "stroke": "#FFFFFF", "stroke_width": round(1.9 * unit, 2)} if kind == "arrow" else {"fill": "#FFFFFF", "stroke": fill, "stroke_width": round(1.7 * unit, 2)}
        shade = [{"color": "#FFFFFFFF", "blur": 1.2 * unit, "dx": 0, "dy": 0}] if kind == "beam" else [{"color": "#00000066", "blur": 6 * unit, "dx": 0, "dy": 2.5 * unit}]
        out.append(_over(ed, tr, c, c.start + u, v - u, "Pointer", follow, kind="shape", shape={"shape": "path", "w": round(w * k, 2), "h": round(h * k, 2), "d": scaled, **look, "join": "round", "shadows": shade}, transform={"anchor": [round(tip[0] / w, 4), round(tip[1] / h, 4)]}))
    return out


@op("screens")
def readable(ed: Ed, clip: Ref = "main", text: float = READ, sharp: float = 1.0, max_zoom: float = 3.0, hold: float = 2.0) -> dict[str, Any]:
    """Go close enough for small interface text to be read on a phone. Where to: the taps or clicks of the recording when they are known, else the
    place that changes, else the main block of text of each page. text: wanted height of a text line in px on a 1080 canvas. Never closer than the
    recording's own pixels (sharp=1.5 allows one and a half times), never a new view before the last one could be read. A screen whose text is
    large enough already stays as it is. Replaces earlier zooms on the clip."""
    out = []
    for _, c in ed.select(clip):
        if c.kind not in ("video", "image", "html", "sequence"):
            continue
        sc.calm(ed, c)
        known = sc.happened(ed, c)
        limit = _sharpest(ed, c, sharp)
        if known.touches:
            stops, _ = _stops(ed, c, known.touches, "auto", hold, text, sharp)
        else:
            stops = _pages(ed, c, text, limit, max_zoom)
        sc.glide(ed, c, sc.route(stops, c.duration))
        ed.touched.append(c.id)
        high = sc.at_rest(ed, c)[0]
        t = (stops[0].t0 + stops[0].t1) / 2 if stops else c.duration * 0.4
        hs = sorted(ln.box[3] - ln.box[1] for ln in sc.read(ed, c, t) if len(ln.text) > 3)
        row: dict[str, Any] = {"clip": c.id, "views": [{"from": round(s.t0, 2), "to": round(s.t1, 2), "zoom": s.zoom, "at": [round(s.x, 3), round(s.y, 3)]} for s in stops]}
        if hs:
            h = hs[len(hs) // 4] * high
            z = max((s.zoom for s in stops), default=1.0)
            row |= {"small_text_px": round(h), "now": round(h * z)}
            unit = min(ed.seq.width, ed.seq.height) / 1080
            if h * z < 0.72 * text * unit:
                ed.warn(_limit_note(ed, c, limit))
        out.append(row)
    if not out:
        raise UserError("There is no recording among these clips")
    return {"clips": out}


def _pages(ed: Ed, c: Clip, text: float, limit: float, most: float) -> list[sc.Stop]:
    """One view for every page that stays long enough to be read."""
    share, high = sc.seen_share(ed, c), sc.at_rest(ed, c)[0]
    unit = min(ed.seq.width, ed.seq.height) / 1080
    n = min(60, max(2, round(c.duration / 0.4)))
    ts = [c.duration * (i + 0.5) / n for i in range(n)] if c.kind != "image" else [0.0, c.duration]
    small = [f.astype(np.int16) for f in sc.look(ed, c, ts, 160)]
    if not small:
        return []
    cuts = [0.0] + [(a + b) / 2 for a, b, p, q in zip(ts, ts[1:], small, small[1:]) if float((np.abs(p - q).max(2) > 28).mean()) > 0.16] + [c.duration]
    act = sc.small_changes(ed, c)
    stops: list[sc.Stop] = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1.4:
            continue
        lines = [ln for ln in sc.read(ed, c, min(b - 0.1, (a + b) / 2)) if len(ln.text) > 2]
        if len(lines) < 2:
            continue
        hs = sorted(ln.box[3] - ln.box[1] for ln in lines)
        z = min(limit, most, text * unit / (hs[len(hs) // 4] * high))
        if z < LEAST:
            continue
        here = [q for t, q in act if a + 0.2 <= t <= b]
        if len(here) >= 3:
            x0, y0, x1, y1 = (float(np.percentile([q[i] for q in here], p)) for i, p in ((0, 10), (1, 10), (2, 90), (3, 90)))
            z, x, y = sc.closest(lines, z, share, 0.7, (x0, y0, x1, y1))
        else:
            pic = sc.look(ed, c, [(a + b) / 2], 480)
            z, x, y = sc.closest(lines, z, share, 0.8, pictures=sc.photos(pic[0], lines) if pic else None)
        if z < LEAST or (z < 1.5 and z * hs[len(hs) // 4] * high < 0.55 * text * unit):  # still too small to read: not worth cutting the page
            continue
        w, h = min(1.0, share[0] / z), min(1.0, share[1] / z)
        z = round(z, 3)
        prev = stops[-1] if stops else None
        if prev and abs(prev.x - x) < 0.35 * w and abs(prev.y - y) < 0.35 * h and abs(prev.zoom / z - 1) < 0.2:
            prev.t1 = b - 0.1  # as good as the view before: stay
            continue
        stops.append(sc.Stop(a + (0.1 if not stops and a == 0 else 0.6), b - 0.1, z, x, y))
    return stops
