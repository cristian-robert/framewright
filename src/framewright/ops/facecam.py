"""The camera beside a screen recording: a small round or rounded picture in a corner, in step with the screen."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Border, Clip, Effect, new_id
from ._screen import look
from .clips import add
from .fields import POSITIONS
from .registry import Ed, op
from .structure import into


def _face(ed: Ed, c: Clip) -> tuple[float, float, float] | None:
    """The middle and the height of the largest face, as shares of the picture."""
    from ..ai._vision_apple import apple

    found = []
    for im in look(ed, c, [c.duration * q for q in (0.2, 0.5, 0.8)], 640):
        try:
            fs = apple().call("vision", img=np.ascontiguousarray(np.dstack([im[..., ::-1], np.full(im.shape[:2], 255, np.uint8)])), do=["faces"])["faces"]
        except UserError:  # the helper is not built on this Mac
            return None
        if fs:
            x0, y0, x1, y1 = max((q["box"] for q in fs), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            found.append(((x0 + x1) / 2, (y0 + y1) / 2, y1 - y0))
    return tuple(float(v) for v in np.median(np.array(found), axis=0)) if found else None  # type: ignore[return-value]


@op("structure")
def facecam(
    ed: Ed, screen: str, camera: str | None = None, at: Any = None, position: str = "bottom_right", shape: Literal["circle", "rounded"] = "circle", size: float = 0.3, margin: float = 0.05,
    focus: list[float] | None = None, mirror: bool = False, border: float | None = None, border_color: str = "#FFFFFF",
) -> dict[str, Any]:  # fmt: skip
    """Picture in picture: the webcam in a corner of a screen recording, in step with it. screen: the screen recording (its asset, or one
    clip of it); if it is not on the timeline yet, it is added. camera: found by itself when both were made by record(what="screen",
    options={"camera": true}); otherwise a video that began at the same moment. Every piece of the screen recording gets its piece of the
    camera; later cuts, trims and speed of the screen are made in the camera too. shape: circle or rounded. size: height as a share of the canvas's short side. position: corners,
    left, right, top, bottom. focus: [x, y] 0..1 of the camera picture to keep in the middle (the face, when one is found). The camera is a
    normal clip afterwards: move, scale and crop it, or run this again with other values."""
    if position not in POSITIONS:
        raise UserError(f"Unknown position {position!r}", f"Positions: {', '.join(POSITIONS)}")
    if not 0.08 <= size <= 1:
        raise UserError("size is a share of the canvas's short side, from 0.08 to 1")
    if screen in ed.doc.assets:
        a = ed.asset(screen)
        pieces = [c for t in ed.seq.tracks if t.type == "video" for c in t.clips if c.asset == a.id]
        if not pieces:
            pieces = [ed.find(add(ed, asset=a.id, at=at)["clip"])[1]]
    else:
        pieces = [ed.find(screen)[1]]
        a = ed.asset(pieces[0].asset or "")
    b = _partner(ed, a, camera)
    W, H = ed.seq.width, ed.seq.height
    side = size * min(W, H)
    wide = side if shape == "circle" else side * (b.width or 16) / (b.height or 9)
    m = margin * min(W, H)
    px, py = POSITIONS[position]
    cell = (m + px * (W - 2 * m - wide), m + py * (H - 2 * m - side), wide, side)
    old = [(t, c) for t in ed.seq.tracks for c in t.clips if c.asset == b.id and any(c.beside == q.id for q in pieces)]
    for t, c in old:  # made earlier by this operation: placed anew
        t.clips.remove(c)
    face = None if focus else "unknown"
    out, where = [], tuple(focus) if focus else (0.5, 0.45)
    for q in pieces:
        if q.src_in >= b.duration:
            ed.warn(f"The camera recording is over before {q.id} begins")
            continue
        end = min(b.duration, q.src_in + (q.duration * q.retime.speed if q.retime.remap is None and not q.retime.ramp and q.retime.freeze is None else b.duration))
        c = ed.find(add(ed, asset=b.id, at=q.start, src_in=q.src_in, src_out=end, retime=q.retime.model_dump())["clip"])[1]
        if c.duration > q.duration or q.retime.remap is not None or q.retime.ramp or q.retime.freeze is not None:
            c.duration = q.duration
        if face == "unknown":
            face = _face(ed, c)
            if face:
                where = (face[0], face[1])
        into(ed, c, cell, where)
        c.transform.flip_h = mirror
        c.radius = round(side / 2 if shape == "circle" else 0.09 * side, 2)
        c.border = Border(width=round(border if border is not None else 4 * min(W, H) / 1080, 2), color=border_color) if border != 0 else None
        c.effects.append(Effect(type="drop_shadow"))
        q.group = c.group = q.group or new_id("g")
        c.name, c.beside = "facecam", q.id
        out.append(c.id)
        ed.touched += [c.id, q.id]
    if not out:
        raise UserError("Nothing of the camera recording lies beside this")
    return {"camera": out, "beside": [q.id for q in pieces], "cell": [round(v) for v in cell], **({"face": [round(v, 3) for v in where]} if isinstance(face, tuple) else {})}


def _partner(ed: Ed, a: Asset, camera: str | None) -> Asset:
    if camera or a.info.get("beside") in ed.doc.assets:
        b = ed.asset(camera or a.info["beside"])
        if b.kind != "video":
            raise UserError(f"{b.id} is not a video")
        return b
    raise UserError(f"No camera recording belongs to {a.id}", 'Give camera=<asset>, or record both at once: record(what="screen", seconds=30, options={"camera": true})')
