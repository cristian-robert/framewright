"""Recordings in drawn devices: one phone, tablet, laptop, browser or window, or several in a straight row."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import Clip, Device, Effect, View
from ..core.timecode import parse_time
from ..render.devices import BAR, HOME, METAL, shell
from . import _screen as sc
from . import clips as cl
from .clips import Ref
from .fields import POSITIONS
from .registry import Ed, op

Type = Literal["auto", "phone", "tablet", "laptop", "browser", "window", "none"]
SIZES = {"small": 0.5, "medium": 0.68, "large": 0.84, "full": 0.96}
SHADOW = "fx_device"
FRAMED = ("video", "image", "svg", "html", "sequence", "generator", "gradient", "solid")


def visible(c: Clip, t: float = 0.0) -> tuple[float, float, float, float]:
    """The uncropped part of the clip's box, as shares: left, top, width, height."""
    x0, y0, x1, y1 = (cl._still(v, t, 1.0) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom))
    return x0, y0, max(1e-3, 1 - x0 - x1), max(1e-3, 1 - y0 - y1)


def outline(ed: Ed, c: Clip, t: float = 0.0) -> tuple[float, float, float, float]:
    """Where a clip with its device lies on the canvas: x, y, w, h."""
    x, y, w, h = cl.picture_box(ed, c, t)
    fx, fy, fw, fh = visible(c, t)
    x, y, w, h = x + fx * w, y + fy * h, fw * w, fh * h
    if c.device is None:
        return x, y, w, h
    g = shell(c.device, w, h)
    return x - g.left, y - g.top, *g.size(w, h)


def place(ed: Ed, c: Clip, cx: float, cy: float, width: float | None = None, height: float | None = None) -> None:
    """Size a clip with its device to a width or height and put its middle at (cx, cy). Whatever moves the clip as a whole is dropped."""
    mw, mh = sc.media_size(ed, c)
    _, _, fw, fh = visible(c)
    vw, vh = fw * mw, fh * mh
    g = shell(c.device, vw, vh) if c.device else None
    tw, th = g.size(vw, vh) if g else (vw, vh)  # everything grows in step, so one measurement gives the scale
    k = min(q for q in (width / tw if width else None, height / th if height else None) if q is not None)
    before = cl.picture_box(ed, c)[2]
    c.size = [round(mw * k, 3), round(mh * k, 3)]
    tf = c.transform
    tf.scale, tf.x, tf.y, tf.anchor = 1.0, 0.0, 0.0, [0.5, 0.5]
    ox, oy, ow, oh = outline(ed, c)
    tf.x, tf.y = round(cx - ox - ow / 2, 3), round(cy - oy - oh / 2, 3)
    for tr in ed.seq.tracks:  # what is drawn on the picture keeps its size against it
        for q in tr.clips:
            if q.follow and q.follow.get("clip") == c.id and q.follow.get("zoom"):
                q.follow = {**q.follow, "zoom": round(float(q.follow["zoom"]) * before / max(1.0, mw * k), 5)}


def guess(ed: Ed, c: Clip) -> str:
    w, h = sc.media_size(ed, c)
    _, _, fw, fh = visible(c)
    r = (h * fh) / (w * fw)
    if r >= 1.6 or r <= 1 / 1.9:
        return "phone"
    return "tablet" if 1.2 <= r else "browser" if (sc.happened(ed, c).pointer != "touch") else "tablet"


def drawn(ed: Ed, c: Clip, type: str, color: str | None, dark: bool, address: str, status: str, time: str) -> tuple[Device, sc.Bars]:
    """The device for this recording: which bars it needs so that nothing of the recording lies under a corner or a camera opening."""
    w, h = sc.media_size(ed, c)
    _, _, fw, fh = visible(c)
    tall = h * fh > w * fw
    d = Device(type=type, color=color or ("silver" if type in ("laptop", "tablet") else "graphite"), dark=dark, address=address)  # type: ignore[arg-type]
    if type not in ("phone", "tablet"):
        return d, sc.Bars()
    has = sc.Bars()
    if status == "recorded" or (status == "auto" and type == "phone" and tall):
        has = sc.bars(ed, c)
    if status == "recorded" and not has.recorded:
        has = sc.Bars(True, 0.0)
    if has.recorded:
        if has.free and type == "phone":
            d.cutout = "island" if has.tall else "hole"
        d.top_color, d.bottom_color = sc.edge_colours(ed, c)
        return d, has
    d.top_color, d.bottom_color = sc.edge_colours(ed, c)
    if type == "tablet":
        d.top, d.bottom = 0.034, 0.03
    elif tall:
        d.cutout = "island"
        d.top, d.bottom = BAR["island"], HOME
    else:
        d.side, d.top, d.bottom = 0.085, 0.02, 0.05
    d.home = True
    if status != "none" and (tall or type == "tablet"):
        d.status = time
    elif type == "phone" and tall:
        d.cutout, d.top = "none", 0.09
    return d, has


def another_screen(ed: Ed, c: Clip, box: tuple[float, float, float, float]) -> None:
    """The device shows another recording now: it takes that shape, inside the place it had. A phone or tablet looks again whether the recording
    brings its own status bar, unless it was told to have none."""
    d, x, y, w, h = c.device, *box
    assert d
    plain = d.top > 0 and not d.status
    if d.type in ("phone", "tablet") and ed.grab and not plain:
        new, has = drawn(ed, c, d.type, d.color, d.dark, d.address, "auto", d.status or "9:41")
        dress(ed, c, new, has, any(e.id == SHADOW for e in c.effects))
    place(ed, c, x + w / 2, y + h / 2, w, h)


def even_out(ed: Ed, cs: list[Clip]) -> bool:
    """Give devices of one type the same outer shape, by a little more screen above and below. False when they are too different for that."""
    if len(cs) < 2:
        return True

    def ratio(c: Clip) -> float:
        w, h = sc.media_size(ed, c)
        _, _, fw, fh = visible(c)
        assert c.device
        x0, y0, x1, y1 = shell(c.device, w * fw, h * fh).screen
        return (y1 - y0) / (x1 - x0)

    for c in cs:
        d = c.device
        if d and d.cutout == "island" and d.top == BAR["island"] and any(q.device and not q.device.top for q in cs):  # beside a screen that needs no bar: the low one
            d.cutout, d.top, d.bottom = "hole", BAR["hole"], 0.05
    rs = [ratio(c) for c in cs]
    if max(rs) - min(rs) > 0.21 or min(rs) < 1:
        return max(rs) - min(rs) < 1e-3
    for c, r in zip(cs, rs):
        more = max(rs) - r
        if more > 1e-4 and c.device:
            c.device.top, c.device.bottom = round(c.device.top + 0.4 * more, 5), round(c.device.bottom + 0.6 * more, 5)
    return True


def dress(ed: Ed, c: Clip, d: Device | None, has: sc.Bars, shadow: bool) -> None:
    """Put the device on the clip: earlier corners and borders go, zooms of the whole clip become zooms on its screen."""
    zoomed = [v for v in (c.transform.scale, c.transform.x, c.transform.y) if isinstance(v, dict) and "base" in v]
    if d is not None and len(zoomed) == 3 and c.view is None:
        _inward(ed, c, has)
    c.radius, c.border, c.device = 0.0, None, d
    if has.height and d is not None:
        c.view = (c.view or View()).model_copy(update={"top": round(has.height, 5)})
    elif c.view is not None:
        c.view = c.view.model_copy(update={"top": 0.0, "bottom": 0.0})
    c.effects = [e for e in c.effects if e.id != SHADOW]
    if d is not None and shadow:
        c.effects.append(Effect(id=SHADOW, type="drop_shadow", params={"opacity": 0.32, "blur": round(0.055 * min(ed.seq.width, ed.seq.height), 1), "distance": round(0.022 * min(ed.seq.width, ed.seq.height), 1)}))


def _inward(ed: Ed, c: Clip, has: sc.Bars) -> None:
    tf = c.transform
    W, H = ed.seq.width, ed.seq.height
    ts = sorted({float(k["t"]) for v in (tf.scale, tf.x, tf.y) for k in v["kf"]})
    eases = {float(k["t"]): k.get("ease", "linear") for k in tf.scale["kf"]}
    base = float(tf.scale["base"])
    want = []
    for t in ts:
        x, y, w, h = cl.picture_box(ed, c, t)
        want.append((t, cl._still(tf.scale, t, 1.0) / base, (W / 2 - x) / w, (H / 2 - y) / h))
    tf.scale, tf.x, tf.y = base, tf.x["base"], tf.y["base"]
    c.view = View(top=has.height)
    rest, aim = cl.framing(ed, c)
    got = [aim(z, x, y) for _, z, x, y in want]
    for i, (owner, name, v0) in enumerate(rest):
        setattr(owner, name, {"kf": [{"t": round(t, 4), "v": round(g[i], 5), "ease": eases.get(t, "linear")} for (t, *_), g in zip(want, got)], "base": v0})


def _share(size: str | float) -> float:
    if isinstance(size, str):
        if size not in SIZES:
            raise UserError(f"Unknown size {size!r}", f"Sizes: {', '.join(SIZES)}, or a number: the share of the canvas the device may take (0.8)")
        return SIZES[size]
    if not 0.05 <= size <= 3:
        raise UserError("size is a share of the canvas, for example 0.8", "Use width or height for pixels")
    return float(size)


def _spot(ed: Ed, position: str | None, w: float, h: float, margin: float, cx: float, cy: float) -> tuple[float, float]:
    """Middle of a device of this size at a named place."""
    W, H = ed.seq.width, ed.seq.height
    if position is None:
        return cx, cy
    if position == "peek":  # stands below the lower edge, its upper part looks in
        return W / 2, H - 0.62 * h + h / 2
    if position not in POSITIONS:
        raise UserError(f"Unknown position {position!r}", f"Positions: {', '.join(POSITIONS)}, peek (looks in from the bottom), or x and y for its middle")
    px, py = POSITIONS[position]
    m = margin * min(W, H)
    if position.endswith("_third"):
        return W / 2, py * H
    return m + w / 2 + px * (W - 2 * m - w), m + h / 2 + py * (H - 2 * m - h)


def text_px(ed: Ed, c: Clip) -> float | None:
    """Height on the canvas of the small text in this screen, at its normal size."""
    hs = sorted(ln.box[3] - ln.box[1] for ln in sc.read(ed, c, c.duration * 0.4) if ln.box[1] > 0.07 and len(ln.text) > 3)
    return hs[len(hs) // 3] * cl.picture_box(ed, c)[3] if len(hs) >= 3 else None


@op("screens")
def device(
    ed: Ed, clip: Ref, type: Type = "auto", size: str | float | None = None, position: str | None = None, x: Any = None, y: Any = None, width: float | None = None, height: float | None = None, margin: float = 0.06,
    color: str | None = None, address: str | None = None, dark: bool | None = None, status: Literal["auto", "recorded", "add", "none"] = "auto", time: str = "9:41", shadow: bool = True, trim: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Put a recording, picture or page into a drawn device: phone, tablet, laptop, browser (address="site.com", dark=true), window (plain, rounded);
    auto chooses by its shape, none takes the device away and leaves the picture in place. The recording is never cut or stretched: the device
    takes its shape, and a phone recording without a status bar gets one above it (status: auto looks, "add", "none", "recorded").
    size: small, medium, large, full or a share of the canvas (0.8), or width / height in px of the whole device. position: center, bottom,
    top_right, lower_third, ..., peek (looks in from the bottom edge), or x, y of its middle. color: graphite, black, silver, white, gold, blue or #hex.
    trim=true leaves out the empty margins left and right of a wide page, so that its content shows larger.
    Call it again to change anything: what you leave out stays. Zooms, taps and pointers keep working on its screen. For several clips
    (all shots shown in the same phone) all get exactly the same place and shape."""
    hits = ed.select(clip)
    for _, c in hits:
        if c.kind not in FRAMED:
            raise UserError(f"{c.id} is a {c.kind} clip and has no screen to show", "Give a video, image, html or nested clip")
    if color is not None and color not in METAL:
        parse_color(color)
    had_place = {c.id for _, c in hits if c.device is not None or cl.in_window(ed, c)}
    if trim:
        both = [sc.margins(ed, c) for _, c in hits]
        for _, c in hits:
            c.crop.left, c.crop.right = (round(min(m[i] for m in both), 4) for i in (0, 1))
    old: dict[str, tuple[float, float, float, float]] = {}
    kinds: dict[str, str] = {}
    for _, c in hits:
        was = c.device
        old[c.id] = outline(ed, c)
        t = was.type if type == "auto" and was else guess(ed, c) if type == "auto" else type
        kinds[c.id] = t
        w0, h0 = sc.media_size(ed, c)
        _, _, fw, fh = visible(c)
        if t == "laptop" and h0 * fh > w0 * fw:
            raise UserError(f"A laptop needs a wide picture, and {c.id} is {w0}x{h0}", 'Use type="phone", "tablet" or "browser"')
        if t == "none":
            dress(ed, c, None, sc.Bars(), False)
        elif was is not None and was.type == t and status == "auto":  # only a change of looks
            c.device = was.model_copy(update={k: v for k, v in (("color", color), ("address", address), ("dark", dark), ("status", time if was.status and time != "9:41" else None)) if v is not None})
            if not shadow:
                c.effects = [e for e in c.effects if e.id != SHADOW]
        else:
            d, has = drawn(ed, c, t, color or (was.color if was and was.type == t else None), bool(dark if dark is not None else was.dark if was else False), address if address is not None else was.address if was else sc.site(ed, c), status, time)
            dress(ed, c, d, has, shadow)
        if c.id not in had_place:
            old[c.id] = (0.0, 0.0, 0.0, 0.0)
        ed.touched.append(c.id)
    if type == "none":
        return {"clips": [c.id for _, c in hits], "device": None, "note": "The picture stays where it was; op layout type full fills the canvas again"}
    framed = [c for _, c in hits]
    even = even_out(ed, framed) if len({kinds[c.id] for c in framed}) == 1 else True
    W, H = ed.seq.width, ed.seq.height
    first: tuple[float, float, float, float] | None = None
    for c in framed:
        ox, oy, ow, oh = old[c.id]
        if first is not None and even:
            place(ed, c, first[0] + first[2] / 2, first[1] + first[3] / 2, width=first[2])
            continue
        nw = parse_time(width, 1) if width else None
        nh = parse_time(height, 1) if height else None
        if nw is None and nh is None:
            if size is None and ow > 0:  # it had a place of its own: stay inside it
                nw, nh = ow, oh
            else:
                k = _share(size if size is not None else "large")
                nw, nh = k * W, k * H
        place(ed, c, W / 2, H / 2, nw, nh)
        _, _, w, h = outline(ed, c)
        cx, cy = _spot(ed, position, w, h, margin, ox + ow / 2 if ow else W / 2, oy + oh / 2 if ow else H / 2)
        cx = cl._still(x, 0.0, W) if x is not None else cx
        cy = cl._still(y, 0.0, H) if y is not None else cy
        c.transform.x, c.transform.y = round(c.transform.x + cx - W / 2, 3), round(c.transform.y + cy - H / 2, 3)
        if first is None:
            first = outline(ed, c)
    out = [{"clip": c.id, "type": c.device.type, "box": [round(v) for v in outline(ed, c)], "screen_scale": round(cl.picture_box(ed, c)[2] / sc.media_size(ed, c)[0], 3)} for c in framed if c.device]
    big = max(q["screen_scale"] for q in out)  # type: ignore[type-var]
    if big > 1.05:
        ed.warn(f"The recording is shown {big:.2f} times its own size and will look soft; a smaller device or a sharper recording helps")
    if ed.grab and (px := text_px(ed, framed[0])) is not None:
        out[0]["small_text_px"] = round(px)
        _legible(ed, px)
    return {"devices": out}


def _legible(ed: Ed, px: float) -> None:
    need = 22 * min(ed.seq.width, ed.seq.height) / 1080
    if px < need:
        ed.warn(f"Small text in the screen is only {px:.0f} px high here and hard to read on a phone (aim for {need * 1.5:.0f}): show the device larger, fewer at once, or use op readable to go closer")


@op("screens")
def devices(
    ed: Ed, clips: list[Any], type: Type | list[Type] = "auto", size: str | float = "full", gap: float | None = None, position: str = "center", x: Any = None, baseline: Any = None, at: Any = None, duration: Any = None,
    labels: list[str] | None = None, label_style: dict[str, Any] | None = None, intro: str | None = None, stagger: float = 0.12, color: str | None = None, address: str | None = None, dark: bool = False, shadow: bool = True, status: Literal["auto", "recorded", "add", "none"] = "auto",
) -> dict[str, Any]:  # fmt: skip
    """Show several devices together, standing on one line with even gaps, centred. clips: clip ids (on different tracks), or
    {"asset":"a_1","src_in":2,"type":"phone","address":..,"color":..} to add them (at, duration). type: one for all, or a list.
    Devices of one type get exactly the same outer size; a phone beside a laptop stands lower, as in life. size: small..full or a share of the
    canvas for the whole row; gap in px (below 0 they overlap, the later in front); baseline: y of their lower edges; position: center, top, bottom.
    labels: a line of text above each. intro: an animation id ("rise", "slide_up", "pop") that brings them in one after the other, stagger seconds apart."""
    n = len(clips)
    if not 2 <= n <= 8:
        raise UserError("devices needs 2 to 8 clips", "For one, use op device")
    kinds = list(type) if isinstance(type, list) else [type] * n
    if len(kinds) != n:
        raise UserError(f"{n} clips but {len(kinds)} types")
    if labels is not None and len(labels) != n:
        raise UserError(f"{n} clips but {len(labels)} labels")
    cs: list[Clip] = []
    own: list[dict[str, Any]] = []
    for i, q in enumerate(clips):
        d: dict[str, Any] = {}
        if isinstance(q, dict):
            d = {k: q.pop(k) for k in ("type", "address", "color", "dark") if k in (q := dict(q))}
            q.setdefault("at", at if at is not None else 0)
            if duration is not None:
                q.setdefault("duration", duration)
            r = cl.add(ed, **q)
            q = r["clip"]
        c = ed.find(str(q))[1]
        if c.kind not in FRAMED:
            raise UserError(f"{c.id} is a {c.kind} clip and has no screen to show")
        if any(c is o for o in cs):
            raise UserError(f"{c.id} is given twice")
        cs.append(c)
        own.append({"type": kinds[i], "address": address, "color": color, "dark": dark, **d})
    t0, t1 = max(c.start for c in cs), min(c.end for c in cs)
    if t1 <= t0:
        raise UserError("These clips are never on screen at the same time", "Put them on different tracks at the same time, for example by giving {asset, src_in} and at, duration")
    for c, o in zip(cs, own):
        t = guess(ed, c) if o["type"] == "auto" else o["type"]
        w0, h0 = sc.media_size(ed, c)
        if t == "none":
            raise UserError("Every clip in the row needs a device", 'Use type "window" for a plain one')
        if t == "laptop" and h0 > w0:
            raise UserError(f"A laptop needs a wide picture, and {c.id} is {w0}x{h0}")
        dev, has = drawn(ed, c, t, o["color"], bool(o["dark"]), o["address"] if o["address"] is not None else sc.site(ed, c), status, "9:41")
        dress(ed, c, dev, has, shadow)
        ed.touched.append(c.id)
    groups: dict[str, list[Clip]] = {}
    for c in cs:
        assert c.device
        groups.setdefault(c.device.type, []).append(c)
    for g in groups.values():
        even_out(ed, g)
    tall = {"laptop": 1.0, "browser": 0.96, "window": 0.96, "tablet": 0.9, "phone": 0.8 if len(groups) > 1 else 1.0}
    W, H = ed.seq.width, ed.seq.height
    space = (0.04 * min(W, H) if gap is None else float(gap))
    shapes = []
    for c in cs:
        place(ed, c, 0, 0, height=1000.0 * tall[c.device.type if c.device else "window"])
        shapes.append(outline(ed, c)[2:])
    share = _share(size)
    rows = sum(w for w, _ in shapes)
    most = max(h for _, h in shapes)
    head = 0.0
    lab = 0.034 * min(W, H) if labels else 0.0
    if labels:
        head = 2.4 * lab
    k = min((share * W - space * (n - 1)) / rows, (share * H - head) / most)
    if k <= 0:
        raise UserError("The gaps leave no room for the devices", "Use a smaller gap")
    total, high = rows * k + space * (n - 1), most * k
    m = 0.06 * min(W, H)
    foot = cl._still(baseline, 0.0, H) if baseline is not None else {"center": (H + high + head) / 2, "top": m + head + high, "bottom": H - m}.get(position, 0.0)
    if not foot:
        raise UserError(f"Unknown position {position!r}", "Use center, top or bottom, or baseline=<y of the lower edges>")
    left = (cl._still(x, 0.0, W) if x is not None else W / 2) - total / 2
    out, made = [], []
    order = {id(c): next(i for i, tr in enumerate(ed.seq.tracks) if c in tr.clips) for c in cs}
    if space < 0 and [order[id(c)] for c in cs] != sorted(order[id(c)] for c in cs):
        ed.warn("The devices overlap, and the later ones are on lower tracks; op move_track changes which is in front")
    for i, (c, (w, h)) in enumerate(zip(cs, shapes)):
        place(ed, c, left + w * k / 2, foot - h * k / 2, height=h * k)
        bx = outline(ed, c)
        if intro:
            pr = {"type": intro, "duration": 0.7, "delay": round(i * stagger, 3)}
            c.anim_in = Clip.model_validate({"kind": "solid", "anim_in": pr}).anim_in
        out.append({"clip": c.id, "type": c.device.type if c.device else "", "box": [round(v) for v in bx]})
        if labels and labels[i]:
            style = {"font": ed.doc.words_font() or "Inter", "weight": 700, "size": round(lab, 1), "color": _against(ed, c, bx), **(label_style or {})}
            px, py, pw, ph = cl.picture_box(ed, c)  # tied to its device, so that it goes wherever that goes
            tie = {"clip": c.id, "point": [round((left + w * k / 2 - px) / pw, 5), round((foot - h * k - 1.1 * lab - py) / ph, 5)]}
            r = cl.add(ed, text={"text": labels[i], **style, "max_width": round(w * k + 0.6 * max(0.0, space)), "fit": True, "max_lines": 1}, at=c.start, duration=c.duration, follow=tie, name=f"Label {i + 1}")
            q = ed.find(r["clip"])[1]
            q.anim_in = c.anim_in.model_copy(update={"type": "fade"}) if c.anim_in else None
            q.group = c.group
            made.append(q.id)
        left += w * k + space
    res: dict[str, Any] = {"devices": out, "baseline": round(foot, 1), "gap": round(space, 1)}
    if made:
        res["labels"] = made
    big = max(cl.picture_box(ed, c)[2] / sc.media_size(ed, c)[0] for c in cs)
    if big > 1.05:
        ed.warn(f"A recording is shown {big:.2f} times its own size and will look soft")
    if ed.grab:
        px = [q for q in (text_px(ed, c) for c in cs) if q is not None]
        if px:
            res["small_text_px"] = round(min(px))
            _legible(ed, min(px))
    return res


def _against(ed: Ed, c: Clip, box: tuple[float, float, float, float]) -> str:
    """Dark or light writing, by what lies behind the place above a device."""
    if ed.grab is None:
        return "#111827"
    H = ed.seq.height
    others = {q.id for tr in ed.seq.tracks for q in tr.clips if tr.type == "video" and q is not c and q.device is None and q.kind not in ("text", "captions")}
    img = ed.grab(ed.doc, ed.seq.id, [(c.start + c.end) / 2], 320, others)[0] if others else None  # type: ignore[call-arg]
    if img is None:
        r, g, b, a = parse_color(ed.seq.background)
        y = (0.2126 * r + 0.7152 * g + 0.0722 * b) * a
    else:
        s = img.shape[1] / ed.seq.width
        part = img[max(0, int((box[1] - 0.08 * H) * s)) : max(2, int(box[1] * s)), max(0, int(box[0] * s)) : max(2, int((box[0] + box[2]) * s)), :3]
        y = float((np.asarray(part, float) @ np.array([0.2126, 0.7152, 0.0722])).mean() / 255) if part.size else 1.0
    return "#111827" if y > 0.45 else "#FFFFFF"
