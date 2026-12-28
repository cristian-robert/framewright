"""What a screen recording shows and where things happen in it: status bar, text, taps, typing. Shared by the operations for screens."""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..capture import log
from ..core import timeline as tl
from ..core.color import parse_color, to_hex
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Track, Transform
from ..core.paths import projects_dir
from ..core.private import quiet
from ..core.retime import clip_time, source_time
from ..media.shown import bare, facts, shown
from .private import settings
from .registry import Ed
from .smart import sidecar

MARKED = "tap markers"
Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in 0..1 of the picture


# --------------------------------------------------------------------------- looking


def media_size(ed: Ed, c: Clip) -> tuple[int, int]:
    """Pixels of the clip's own picture."""
    if c.asset:
        a = ed.asset(c.asset)
        return a.width or ed.seq.width, a.height or ed.seq.height
    if c.kind == "sequence":
        s = ed.doc.seq(c.sequence)
        return s.width, s.height
    if c.html and c.html.width and c.html.height:
        return c.html.width, c.html.height
    return ed.seq.width, ed.seq.height


def look(ed: Ed, c: Clip, times: list[float], width: int = 480) -> list[np.ndarray]:
    """The clip's whole picture alone at clip times, RGB."""
    if ed.grab is None:
        return []
    w, h = media_size(ed, c)
    W, H = max(16, w // 2 * 2), max(16, h // 2 * 2)
    q = Clip(kind=c.kind, asset=c.asset, sequence=c.sequence, html=c.html, start=0, duration=c.duration, src_in=c.src_in, retime=c.retime, size=[W, H], transform=Transform())
    q.id = c.id
    s = Sequence(id="_s", width=W, height=H, fps=ed.fps, background="#FFFFFF", tracks=[Track(id="v1", clips=[q])])
    d = Project(id="_look", name="x", active="_s", assets=ed.doc.assets, sequences={**ed.doc.sequences, "_s": s}, tracks_data=ed.doc.tracks_data)
    return [f[..., :3] for f in ed.grab(d, "_s", [min(max(0.0, t), max(0.0, c.duration - 0.5 / ed.fps)) for t in times], min(width, W))]


def accent(ed: Ed) -> str | None:
    """The first strong colour of the brand kit; white, black and greys are for backgrounds."""
    colors = ed.doc.brand.get("colors")
    for x in colors.values() if isinstance(colors, dict) else colors if isinstance(colors, list) else []:
        try:
            r, g, b, a = parse_color(x)
        except (UserError, TypeError, ValueError):
            continue
        if a > 0.5 and max(r, g, b) - min(r, g, b) > 0.25:
            return to_hex((r, g, b, 1.0))
    return None


@dataclass(frozen=True)
class Line:
    text: str
    box: Box
    words: tuple[tuple[str, Box], ...] = ()


_read: OrderedDict[tuple[Any, ...], list[Line]] = OrderedDict()


def read(ed: Ed, c: Clip, t: float) -> list[Line]:
    """The text on screen at a clip time. Empty when this Mac cannot read it."""
    a = ed.doc.assets.get(c.asset or "")
    key = (json.dumps(facts(shown(ed.doc, a))), round(source_time(c, t, a.duration or None), 2)) if a else None
    if key is not None and key in _read:
        _read.move_to_end(key)
        return _read[key]
    got = look(ed, c, [t], 2560 if media_size(ed, c)[0] > media_size(ed, c)[1] else 1200)
    if not got:
        return []
    from ..ai._vision_apple import apple

    img = got[0]
    bgra = np.dstack([img[..., ::-1], np.full(img.shape[:2], 255, np.uint8)])
    try:
        raw = apple().call("vision", img=np.ascontiguousarray(bgra), do=["text"], langs=[], min_height=0.0, words=True)["text"]
    except UserError:  # the helper is not built on this Mac
        return []
    box = lambda b: (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    out = [Line(q["text"], box(q["box"]), tuple((w, box(b)) for w, b in q.get("words", []))) for q in raw if q["conf"] >= 0.3 and q["text"].strip()]
    if key is not None:
        _read[key] = out
        while len(_read) > 300:
            _read.popitem(last=False)
    return out


def find_text(lines: list[Line], query: str) -> tuple[float, Box, str] | None:
    """Best match for a label: how good (0..1), its box, the line it stands in."""
    from ..ai.tools_vision import like, squash

    want = squash(query)
    best: tuple[float, Box, str] | None = None
    for ln in lines:
        whole = squash(ln.text)
        r, b = like(whole, want), ln.box
        ws = [(squash(w), q) for w, q in ln.words]
        for i in range(len(ws)):
            s = ""
            for j in range(i, min(len(ws), i + 10)):
                s += ws[j][0]
                k = like(s, want)
                if k > r + 1e-6:
                    qs = [q for _, q in ws[i : j + 1]]
                    r, b = k, (min(q[0] for q in qs), min(q[1] for q in qs), max(q[2] for q in qs), max(q[3] for q in qs))
        if r < 0.8 and want and want in whole:
            r = 0.8
        if r >= 0.75 and (best is None or r > best[0] + 1e-6):
            best = (r, b, ln.text)
    return best


# --------------------------------------------------------------------------- phone screens


@dataclass(frozen=True)
class Bars:
    """What a phone recording already has at its top."""

    recorded: bool = False
    height: float = 0.0  # share of the picture's height
    opening: bool = False  # a camera opening is part of the picture
    free: bool = False  # the middle of the bar is empty, a drawn opening hides nothing
    tall: bool = False  # a bar of the height that goes with a wide opening


def _dark_pill(img: np.ndarray) -> tuple[int, int] | None:
    """Rows of a recorded camera opening: a black bar in the middle of the top with something lighter around it."""
    h, w = img.shape[:2]
    y = img[: round(0.2 * w)].max(2) if h > 0.2 * w else img.max(2)
    col = y[:, w // 2 - 2 : w // 2 + 3].max(1) < 42
    rows = np.flatnonzero(col)
    if not len(rows) or rows[0] < 0.008 * w:
        return None
    a = int(rows[0])
    b = a
    while b + 1 < len(col) and col[b + 1]:
        b += 1
    tall = (b - a + 1) / w
    if not 0.045 < tall < 0.125:
        return None
    mid = y[(a + b) // 2] < 42
    lo = hi = w // 2
    while lo > 0 and mid[lo - 1]:
        lo -= 1
    while hi < w - 1 and mid[hi + 1]:
        hi += 1
    return (a, b) if 0.2 < (hi - lo + 1) / w < 0.45 else None


def bars(ed: Ed, c: Clip) -> Bars:
    """Whether a tall recording brings its own status bar."""
    w, h = media_size(ed, c)
    if h < 1.5 * w or ed.grab is None:
        return Bars()
    imgs = look(ed, c, [c.duration * k for k in (0.05, 0.35, 0.65, 0.95)], 600)
    W = imgs[0].shape[1]
    pills = [_dark_pill(i) for i in imgs]
    pill = max((p for p in pills if p), key=lambda p: p[1], default=None) if sum(p is not None for p in pills) >= 2 else None
    clock = next((ln.box for t in (0.35, 0.05) for ln in read(ed, c, c.duration * t) if ln.box[3] * h < 0.17 * w and re.match(r"\W*\d{1,2}[:.]\d{2}\b", ln.text)), None)
    if pill is None and clock is None:
        return Bars()
    H = imgs[0].shape[0]
    end = max(pill[1] if pill else 0, round(clock[3] * H) if clock else 0)
    # the bar ends in the empty rows between it and the page
    busy = np.zeros(H, bool)
    for i in imgs:
        busy[: H // 4] |= np.ptp(i[: H // 4].astype(np.int16), axis=1).max(1) > 14
    nxt = next((y for y in range(end + 2, H // 4) if busy[y]), end + round(0.05 * W))
    low = min((end + nxt) / 2, end + 0.04 * W)
    mid = [i[: round(low), round(0.34 * W) : round(0.66 * W)] for i in imgs]
    free = pill is None and all(np.ptp(m.reshape(-1, 3).astype(np.int16), axis=0).max() < 14 for m in mid)
    return Bars(True, low / H, pill is not None, free, clock is not None and (clock[1] + clock[3]) / 2 * h > 0.066 * w)


def edge_colours(ed: Ed, c: Clip) -> tuple[Any, Any]:
    """Colours of the picture's first and last rows, following the recording when they change."""
    if ed.grab is None:
        return "#FFFFFF", "#FFFFFF"

    def at(ts: list[float]) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for i in look(ed, c, ts, 200):
            n, m = max(1, round(len(i) * 0.006)), max(1, round(i.shape[1] * 0.02))
            rim = np.concatenate([i[:, :m], i[:, -m:]], 1)  # beside what scrolls by: a header fills the corners too, a card does not
            out.append((np.median(rim[:n].reshape(-1, 3), 0), np.median(rim[-n:].reshape(-1, 3), 0)))
        return out

    n = min(14, max(2, round(c.duration / 0.5)))
    ts = [c.duration * (k + 0.5) / n for k in range(n)]
    got = at(ts)
    made: list[Any] = []
    for side in (0, 1):
        ks: list[dict[str, Any]] = [{"t": 0.0, "v": to_hex((*(got[0][side] / 255), 1.0)), "ease": "hold"}]
        for k in range(1, n):
            if np.abs(got[k][side] - got[k - 1][side]).max() <= 6:
                continue
            lo, hi, a = ts[k - 1], ts[k], got[k - 1][side]
            if len(ks) < 6:
                while hi - lo > 1.01 / ed.fps:  # the frame on which it changes
                    mid = (lo + hi) / 2
                    if np.abs(at([mid])[0][side] - a).max() <= 6:
                        lo = mid
                    else:
                        hi = mid
            ks.append({"t": round(math.floor(hi * ed.fps + 1e-6) / ed.fps, 4), "v": to_hex((*(got[k][side] / 255), 1.0)), "ease": "hold"})
        made.append(ks[0]["v"] if len(ks) == 1 else {"kf": ks})
    return made[0], made[1]


# --------------------------------------------------------------------------- what happens


@dataclass
class Touch:
    """A tap or click, in clip time."""

    t: float
    x: float
    y: float
    box: Box | None = None
    label: str = ""
    until: float = 0.0  # typing or another action that goes on in the same place

    def area(self) -> Box:
        return self.box or (self.x, self.y, self.x, self.y)


@dataclass
class Happened:
    touches: list[Touch] = field(default_factory=list)
    pointer: str = ""  # "touch", "mouse" or unknown
    source: str = ""


def recorded(ed: Ed, asset: str | None) -> dict[str, Any] | None:
    """The recording log of an asset. An upscaled or cleaned copy has the one of the recording it was made from."""
    a = ed.doc.assets.get(asset or "")
    while a is not None:
        if (d := log.load(projects_dir() / ed.doc.id, a.id)) is not None:
            return d
        a = ed.doc.assets.get(a.derived_from or "")
    return None


def _marked(ed: Ed, c: Clip) -> Happened:
    """Taps that were put on the clip by hand, read back from their markers: contact is where a marker is smallest."""
    out = []
    for tr in ed.seq.tracks:
        for q in tr.clips:
            p = (q.follow or {}).get("point")
            if q.name == "Tap" and p and (q.follow or {}).get("clip") == c.id and isinstance(q.transform.scale, dict):
                k = min(q.transform.scale["kf"], key=lambda k: k["v"])
                b = (q.follow or {}).get("box")
                out.append(Touch(round(q.start + k["t"] - c.start, 4), float(p[0]), float(p[1]), (float(b[0]), float(b[1]), float(b[2]), float(b[3])) if b else None))
    return Happened(sorted(out, key=lambda t: t.t), "touch", MARKED) if out else Happened()


def site(ed: Ed, c: Clip) -> str:
    """The address a recording of ours was made of, without protocol and path; nothing for pages on this Mac."""
    from urllib.parse import urlsplit

    how = log.recipe(projects_dir() / ed.doc.id, c.asset or "") or {}
    steps = how.get("steps")
    urls = [str(s["url"]) for s in steps if isinstance(s, dict) and s.get("url")] if isinstance(steps, list) else []
    host = urlsplit(urls[-1]).hostname or "" if urls else ""
    return "" if host in ("localhost", "") or host.replace(".", "").isdigit() or host.endswith(".local") else host.removeprefix("www.")


def touch_of(ed: Ed, c: Clip, q: dict[str, Any]) -> Touch | None:
    """A logged tap in the time of the clip, or None when the clip does not show that moment. Its label goes into replies, so it says nothing that is covered."""
    t, b = clip_time(c, float(q["t"])), q.get("box")
    if t is None or not 0 <= t < c.duration:
        return None
    return Touch(float(t), float(q["x"]), float(q["y"]), (float(b[0]), float(b[1]), float(b[2]), float(b[3])) if b else None, quiet(str(q.get("label") or q.get("name") or ""), settings(ed.doc, ed.doc.assets[c.asset]) if c.asset in ed.doc.assets else {}), float(t))


def by_label(ed: Ed, c: Clip, label: str, nth: int | None) -> Touch | None:
    """A logged tap by the name of its step, else by the words on what was tapped. Without nth: the first one this clip shows."""
    known = recorded(ed, c.asset)
    if known is None:
        return None
    seen = [q for n in range(1, len(known.get("clicks", [])) + 1) if (q := log.find(known, label, n))]
    seen = seen or [q for q in known.get("clicks", []) if str(q.get("name") or "").casefold() == label.casefold()]
    if nth is not None and seen:
        if not 1 <= nth <= len(seen):
            raise UserError(f"{label!r} was tapped {len(seen)} times in this recording, not {nth}")
        seen = [seen[nth - 1]]
    hit = next((t for q in seen if (t := touch_of(ed, c, q))), None)
    if seen and hit is None:
        raise UserError(f"{label!r} was tapped at {float(seen[0]['t']):.2f}s of the recording, and {c.id} does not show that moment", f'It shows {tl.source_range(c)[0]:.2f}-{tl.source_range(c)[1]:.2f}s. To mark these words without a tap in the log use {{"text": "{label}", "t": seconds}}')
    return hit


def happened(ed: Ed, c: Clip, asset: str | None = None) -> Happened:
    """Taps and clicks in the part of a recording this clip shows: from the recording log, else from detect_cursor, else from tap markers."""
    aid = asset or c.asset
    known = recorded(ed, aid)
    if known is not None:
        out, clicks, pointer, src = [], known.get("clicks", []), str(known.get("pointer", "")), "recording log"
    else:
        d = sidecar(ed, aid or "", "detect_cursor")
        if d is None:
            return _marked(ed, c)
        out, clicks, pointer, src = [], d.get("clicks", []), "mouse", "detect_cursor"
    ends = sorted((float(a["t"]), float(a.get("end", a["t"]))) for a in (known or {}).get("actions", []) if a.get("do") == "type")
    for i, q in enumerate(clicks):
        if (hit := touch_of(ed, c, q)) is None:
            continue
        until = hit.t
        nxt = float(clicks[i + 1]["t"]) if i + 1 < len(clicks) else 1e9
        for a0, a1 in ends:  # what is typed goes into the field that was tapped before
            if float(q["t"]) - 0.05 <= a0 < nxt:
                e = clip_time(c, a1)
                until = max(until, e if e is not None else c.duration)
        hit.until = until
        out.append(hit)
    return Happened(sorted(out, key=lambda q: q.t), pointer, src)


@dataclass(frozen=True)
class Scan:
    small: tuple[tuple[float, Box], ...] = ()  # source time and place of something small that changed: typed letters, a caret, a ticked box
    turns: tuple[float, ...] = ()  # source times at which most of the screen became another one


_scans: OrderedDict[tuple[Any, ...], Scan] = OrderedDict()


def _scan(ed: Ed, c: Clip) -> Scan:
    """Goes through the shown part of a recording once."""
    import cv2

    from ..ai._vision_io import Source

    if c.kind != "video" or not c.asset:
        return Scan()
    a = ed.asset(c.asset)
    lo, hi = tl.source_range(c)
    if hi - lo < 0.1:
        return Scan()
    key = (a.path, a.mtime, round(lo, 2), round(hi, 2))
    if key in _scans:
        return _scans[key]
    src = Source(bare(a, "looks at where something changes, returns times and boxes"))
    W, H = src.fit(640)
    small: list[tuple[float, Box]] = []
    turns: list[float] = []
    prev: np.ndarray | None = None
    for f in src.frames(lo, hi, "gray", (W, H), 0.12):
        if prev is not None:
            m = (cv2.absdiff(f.img, prev) > 24).astype(np.uint8)
            share = float(m.mean())
            # a page of text is mostly paper: count the places that changed, not the pixels
            if share > 0.03 and float((cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA) > 0.02).mean()) > 0.45:
                turns.append(f.t)
            elif 2 / (W * H) < share < 0.06:
                n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, 9), np.uint8)))
                q = st[1:][st[1:, 4] > 12]
                if n > 1 and len(q):
                    x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), (q[:, 0] + q[:, 2]).max(), (q[:, 1] + q[:, 3]).max()
                    if x1 - x0 < 0.6 * W and y1 - y0 < 0.35 * H:
                        small.append((f.t, (float(x0 / W), float(y0 / H), float(x1 / W), float(y1 / H))))
        prev = f.img
    _scans[key] = got = Scan(tuple(small), tuple(turns))
    while len(_scans) > 60:
        _scans.popitem(last=False)
    return got


def small_changes(ed: Ed, c: Clip) -> list[tuple[float, Box]]:
    """Where something small changes on the screen, in clip time. Whole new pages are left out."""
    return [(float(t), b) for s, b in _scan(ed, c).small if (t := clip_time(c, s)) is not None]


def turns(ed: Ed, c: Clip) -> list[float]:
    """Clip times at which another page came up."""
    return sorted(float(t) for s in _scan(ed, c).turns if (t := clip_time(c, s)) is not None)


# --------------------------------------------------------------------------- where the camera goes


@dataclass
class Stop:
    """A close view that must be in place from t0 to t1. x, y: the point of the picture in its middle."""

    t0: float
    t1: float
    zoom: float
    x: float
    y: float
    leave: float = 0.8  # seconds for the move out, shorter when the page it was made for is gone


TRAVEL = 0.8  # seconds for a move
SETTLE = 0.1  # the picture stands still this long before a tap


def seen_box(ed: Ed, c: Clip) -> Box:
    """The part of the picture that shows at rest, 0..1; beyond that with bars around the picture."""
    from .clips import in_window, picture_box, resting, window_of

    if in_window(ed, c):
        left, top, right, low = window_of(ed, c)
        z, vx, vy = (float(resting(q, d)) for q, d in ((c.view.zoom, 1.0), (c.view.x, 0.5), (c.view.y, 0.5))) if c.view else (1.0, 0.5, 0.5)
        return (left - 0.5) / z + vx, (top - 0.5) / z + vy, (right - 0.5) / z + vx, (low - 0.5) / z + vy
    tf = c.transform
    still = c.model_copy(update={"transform": tf.model_copy(update={"scale": resting(tf.scale, 1.0), "x": resting(tf.x, "50%"), "y": resting(tf.y, "50%")})})
    x, y, w, h = picture_box(ed, still)
    return -x / w, -y / h, (ed.seq.width - x) / w, (ed.seq.height - y) / h


def seen_share(ed: Ed, c: Clip) -> tuple[float, float]:
    """How much of the picture's width and height shows at rest."""
    b = seen_box(ed, c)
    return b[2] - b[0], b[3] - b[1]


def at_rest(ed: Ed, c: Clip) -> tuple[float, float]:
    """Canvas px per picture height, and canvas px per pixel of the recording, both without a zoom."""
    from .clips import in_window, picture_box, resting

    tf = c.transform
    still = c.model_copy(update={"transform": tf.model_copy(update={"scale": resting(tf.scale, 1.0)})})
    _, _, w, h = picture_box(ed, still)
    z = float(resting(c.view.zoom, 1.0)) if c.view and in_window(ed, c) else 1.0
    return h * z, w * z / media_size(ed, c)[0]


def route(stops: list[Stop], dur: float, stay: bool = False) -> list[tuple[float, Stop | None, str]]:
    """Keys (time, view or None for the resting view, ease) for a calm way through the stops: direct from one to the next when they are near
    each other or follow quickly, else out to the whole picture and in again. No view lasts shorter than it takes to look at it.
    stay: the resting view hides a part of the recording, so the camera never goes back to it."""
    if not stops:
        return []
    ease = "in_out_cubic"
    keys: list[tuple[float, Stop | None, str]] = []
    first = stops[0]
    arrive = first.t0 - SETTLE
    if arrive < 0.35 or stay:
        keys.append((0.0, first, "linear"))
    else:
        keys += [(max(0.0, arrive - TRAVEL), None, ease), (arrive, first, "linear")]
    for a, b in zip(stops, stops[1:]):
        arrive = b.t0 - SETTLE
        near = math.hypot(a.x - b.x, a.y - b.y) * min(a.zoom, b.zoom) < 0.55
        free = arrive - a.t0
        if not near and not stay and free - 2 * TRAVEL > 0.8 and arrive - 2 * TRAVEL > a.t1 - 1.2:
            leave = min(a.t1, arrive - 2 * TRAVEL)
            keys += [(leave, a, ease), (leave + a.leave, None, "linear")]
            if arrive - TRAVEL > leave + a.leave + 1e-3:
                keys.append((arrive - TRAVEL, None, ease))
            else:
                keys[-1] = (leave + a.leave, None, ease)
            keys.append((arrive, b, "linear"))
        else:
            go = max(a.t0 + 0.15, arrive - TRAVEL)
            keys += [(go, a, ease), (max(go + 0.3, arrive), b, "linear")]
    last = stops[-1]
    if last.t1 + last.leave <= dur - 0.2 and not stay:
        keys += [(last.t1, last, ease), (last.t1 + last.leave, None, "linear")]
    return keys


def glide(ed: Ed, c: Clip, keys: list[tuple[float, Stop | None, str]], settle: bool = False) -> None:
    """Write the way of the camera into the clip: inside its window, or as a zoom of the whole picture. settle: the first view becomes the resting one."""
    from .clips import framing

    rest, aim = framing(ed, c)
    base = tuple(v for _, _, v in rest)
    vals = [base if s is None else aim(s.zoom, s.x, s.y) for _, s, _ in keys]
    for i, (owner, name, v0) in enumerate(rest):
        setattr(owner, name, {"kf": [{"t": round(t, 4), "v": round(v[i], 5), "ease": e} for (t, _, e), v in zip(keys, vals)], "base": round(vals[0][i] if settle else v0, 5)} if len(keys) > 1 or (keys and not settle) else vals[0][i] if keys else v0)


def calm(ed: Ed, c: Clip) -> bool:
    """Take earlier zooms off the clip. True when there were some."""
    from .clips import resting

    had = False
    for owner, names in ((c.transform, ("scale", "x", "y")), (c.view, ("zoom", "x", "y"))):
        for n in names if owner is not None else ():
            v = getattr(owner, n)
            if isinstance(v, dict) and "base" in v:
                setattr(owner, n, resting(v, None))
                had = True
    del ed
    return had


# --------------------------------------------------------------------------- another canvas shape


def is_screen(ed: Ed, c: Clip) -> bool:
    """A recording of a screen: its log or pointer is known, or it is flat and full of small text."""
    if happened(ed, c).source or {"recording", "screen"} & {*(ed.asset(c.asset).tags if c.asset else [])}:
        return True
    if ed.grab is None:
        return False
    f = look(ed, c, [c.duration * 0.4], 640)[0].astype(np.int16)
    flat = float((np.abs(np.diff(f, axis=1)).max(2) <= 1).mean())
    return flat > 0.62 and len(read(ed, c, c.duration * 0.4)) >= 6


def attention(ed: Ed, c: Clip) -> tuple[list[Touch], str]:
    """Taps and clicks, and between them the places where something is typed or changes; with nothing of that, where the pointer rests."""
    known, near, share = happened(ed, c), small_changes(ed, c), seen_share(ed, c)
    out = [Touch(q.t, q.x, q.y, q.box, q.label, max(q.until, q.t + 0.3)) for q in known.touches]
    runs: list[list[Any]] = []  # first and last time, area, how many changes
    for t, b in near:
        mine = next((q for q in out if q.t - 0.05 <= t <= q.until), None)
        if mine:  # what is typed after a tap widens the view on it
            q = mine.area()
            if abs((b[1] + b[3]) / 2 - (q[1] + q[3]) / 2) < 0.12 and b[2] - b[0] < share[0]:
                mine.box = (min(q[0], b[0]), min(q[1], b[1]), max(q[2], b[2]), max(q[3], b[3]))
            continue
        last = runs[-1] if runs else None
        if last and t - last[1] < 0.7 and abs((b[1] + b[3]) / 2 - (last[2][1] + last[2][3]) / 2) < 0.1 and max(b[2], last[2][2]) - min(b[0], last[2][0]) < 0.9 * min(1.0, share[0]):
            q = last[2]
            last[1], last[2], last[3] = t, (min(q[0], b[0]), min(q[1], b[1]), max(q[2], b[2]), max(q[3], b[3])), last[3] + 1
        else:
            runs.append([t, t, b, 1])
    around = lambda b: (max(0.0, b[0] - 0.03), max(0.0, b[1] - 0.02), min(1.0, b[2] + 0.03), min(1.0, b[3] + 0.02))  # noqa: E731 - the field is larger than its letters
    typed = [Touch(a, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, around(b), "", e) for a, e, b, n in runs if n >= 3 and e - a > 0.25]
    how = known.source or ("typing" if typed else "")
    out = sorted([*out, *typed], key=lambda q: q.t)
    if not out and (tid := next((v for v in ed.doc.tracks_data.values() if v.get("asset") == c.asset and str(v.get("name", "")).endswith(" pointer")), None)):
        ts = np.asarray(tid["t"], float)
        for a in np.arange(0, c.duration, 2.5):
            lo, hi = source_time(c, float(a)), source_time(c, float(min(c.duration, a + 2.5)))
            m = (ts >= min(lo, hi)) & (ts <= max(lo, hi))
            if m.any():
                x, y = (float(np.median(np.asarray(tid[k], float)[m])) for k in ("x", "y"))
                out.append(Touch(float(a) + 0.4, x, y, until=float(a) + 2.0))
        how = "pointer"
    return out, how


def photos(img: np.ndarray, lines: list[Line]) -> list[Box]:
    """Pictures on a page: areas full of detail that are not text."""
    import cv2

    h, w = img.shape[:2]
    n = max(4, round(w / 60))
    H, W = h // n, w // n
    cells = img[: H * n, : W * n].reshape(H, n, W, n, 3).astype(np.float32)
    busy = (cells.std((1, 3)).max(2) > 9).astype(np.uint8)
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        busy[int(y0 * H) : int(np.ceil(y1 * H)), int(x0 * W) : int(np.ceil(x1 * W))] = 0
    k, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(busy, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    return [(q[0] / W, q[1] / H, (q[0] + q[2]) / W, (q[1] + q[3]) / H) for q in st[1:k] if q[2] * q[3] > 0.02 * W * H and q[4] > 0.5 * q[2] * q[3]]


def block(lines: list[Line], w: float, h: float, area: Box | None = None, pictures: list[Box] | None = None) -> tuple[float, float, float]:
    """Middle of the view of size w x h that shows most text and pictures uncut, and how much of what it touches is uncut (0..1). Large text
    and the upper left count more. area: must be in it."""
    weight = [len(ln.text) * (ln.box[3] - ln.box[1]) for ln in lines]
    parts = [(ln.box, v) for ln, v in zip(lines, weight)]
    sizes = [(b[2] - b[0]) * (b[3] - b[1]) for b in pictures or []]
    parts += [(b, 0.5 * sum(weight) * a / sum(sizes)) for b, a in zip(pictures or [], sizes)]

    def places(size: float, lo: float, hi: float) -> np.ndarray:
        if size >= 1:
            return np.array([0.5])
        a, b = size / 2, 1 - size / 2
        if area is not None:  # with some room around it, as far as there is any
            room = min(0.08 * size, max(0.0, (size - (hi - lo)) / 2))
            a, b = max(a, min(b, hi + room - size / 2)), min(b, max(a, lo - room + size / 2))
        return np.linspace(a, b, max(1, round((b - a) / 0.02) + 1)) if b > a else np.array([(a + b) / 2])

    q = area or (0.0, 0.0, 1.0, 1.0)
    cx, cy = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2
    xs, ys = places(w, q[0], q[2]), places(h, q[1], q[3])
    if not parts:
        return float(xs[np.argmin(np.abs(xs - cx))]), float(ys[np.argmin(np.abs(ys - cy))]), 1.0
    b = np.array([p for p, _ in parts])
    b[:, 0], b[:, 2] = np.maximum(0, b[:, 0] - 0.012), np.minimum(1, b[:, 2] + 0.012)  # a little air at both ends
    much = np.array([v for _, v in parts])
    ix = np.clip(np.minimum(b[:, 2], xs[:, None] + w / 2) - np.maximum(b[:, 0], xs[:, None] - w / 2), 0, None) / np.maximum(1e-6, b[:, 2] - b[:, 0])
    iy = np.clip(np.minimum(b[:, 3], ys[:, None] + h / 2) - np.maximum(b[:, 1], ys[:, None] - h / 2), 0, None) / np.maximum(1e-6, b[:, 3] - b[:, 1])
    part = iy[:, None] * ix[None]  # rows, columns, things
    head = (b[:, 0] >= xs[:, None] - w / 2 - 1e-3)[None]  # a line without its beginning cannot be read at all
    v = (np.where(part > 0.98, part, 0.25 * part * head) * much).sum(2) * (1.06 - 0.06 * ys[:, None] - 0.03 * xs[None])
    if area is not None:
        v = v * (1 - 0.1 * (np.abs(xs[None] - cx) / w + np.abs(ys[:, None] - cy) / h))
    i, j = np.unravel_index(int(np.argmax(v)), v.shape)
    # only what is cut at the sides counts: a list that goes on below is no mistake
    touched = (ix[j] > 0.02) & (iy[i] > 0.5)
    cost = much * np.where(head[0, j], 1.0, 2.0) * touched
    uncut = float((cost * (ix[j] > 0.97)).sum() / max(1e-9, cost.sum())) if touched.any() else 1.0
    return float(xs[j]), float(ys[i]), uncut


def closest(lines: list[Line], z: float, share: tuple[float, float], uncut: float, area: Box | None = None, pictures: list[Box] | None = None) -> tuple[float, float, float]:
    """The closest view up to zoom z in which lines of text are not cut off at the sides: zoom, x, y."""
    best = (1.0, 0.5, 0.5)
    for k in np.linspace(z, 1.0, 9) if z > 1 else [z]:
        w, h = min(1.0, share[0] / k), min(1.0, share[1] / k)
        if area is not None and (area[2] - area[0] > 0.95 * w or area[3] - area[1] > 0.95 * h) and k > 1.01:
            continue
        x, y, whole = block(lines, w, h, area, pictures)
        best = (float(k), x, y)
        if whole >= uncut:
            break
    return best


def margins(ed: Ed, c: Clip) -> tuple[float, float]:
    """Empty strips at the left and right of a page, as shares of its width: nothing in them changes from side to side."""
    imgs = [i.astype(np.int16) for i in look(ed, c, [c.duration * k for k in (0.05, 0.3, 0.55, 0.8, 0.97)], 480)]
    if not imgs:
        return 0.0, 0.0
    W = imgs[0].shape[1]
    calm = np.ones(W - 1, bool)
    for i in imgs:
        calm &= (np.abs(np.diff(i, axis=1)).max(2) > 10).mean(0) < 0.004
    stop = np.flatnonzero(~calm)
    if not len(stop):
        return 0.0, 0.0
    room = 0.02
    return max(0.0, float(stop[0]) / W - room), max(0.0, 1 - float(stop[-1] + 1) / W - room)


def keep_in_view(ed: Ed, c: Clip) -> dict[str, Any]:
    """Aim a recording that fills the canvas at what is tapped, clicked or typed. The clip has fit cover and no zoom of its own."""
    share, density = seen_share(ed, c), at_rest(ed, c)[1]
    want, how = attention(ed, c)
    if not want:
        lines = [ln for ln in read(ed, c, c.duration * 0.4) if len(ln.text) > 2]
        if not lines:
            return {"clip": c.id, "aimed_at": "the middle: nothing is known about this recording"}
        x, y, _ = block(lines, min(1.0, share[0]), min(1.0, share[1]))
        want, how = [Touch(0.0, x, y, until=c.duration)], "text"
    # as large as the canvas asks, but not beyond the recording's pixels and not so close that an element does not fit
    wide, high = (max(q.area()[i + 2] - q.area()[i] for q in want) for i in (0, 1))
    z = min(1.0, 1.0 / density, share[0] * 0.9 / max(1e-3, wide), share[1] * 0.9 / max(1e-3, high))
    z = max(z, min(1.0, *share))
    # one way through all places; a place that is in view already needs no move
    vw, vh = min(1.0, share[0] / z), min(1.0, share[1] / z)
    stops: list[Stop] = []
    for q in want:
        b = q.area()
        if stops:
            p = stops[-1]
            inside = b[0] >= p.x - 0.46 * vw and b[2] <= p.x + 0.46 * vw and b[1] >= p.y - 0.46 * vh and b[3] <= p.y + 0.46 * vh
            if inside or q.t - p.t1 < 0.25:
                p.t1 = max(p.t1, q.until)
                continue
        x, y = block(read(ed, c, q.t), vw, vh, b)[:2] if how != "text" else (q.x, q.y)
        stops.append(Stop(q.t, max(q.t, q.until), z, max(vw / 2, min(1 - vw / 2, x)), max(vh / 2, min(1 - vh / 2, y))))
    keys: list[tuple[float, Stop | None, str]] = [(0.0, stops[0], "in_out_cubic")]
    for p, n in zip(stops, stops[1:]):
        arrive = n.t0 - SETTLE
        keys += [(min(arrive - 0.15, max(p.t1, arrive - 0.9)), p, "in_out_cubic"), (arrive, n, "linear")]
    glide(ed, c, keys, settle=True)
    if share[0] / z > 1.001 or share[1] / z > 1.001:  # the canvas beside it takes the colour of the page
        from ..core.model import Background

        top, _ = edge_colours(ed, c)
        c.background = Background(type="color", color=top if isinstance(top, str) else top["kf"][0]["v"])
    return {"clip": c.id, "aimed_at": how, "views": [{"from": round(q.t0, 2), "at": [round(q.x, 3), round(q.y, 3)]} for q in stops[:12]], **({"size": round(density * z, 2)} if z < 1 else {})}
