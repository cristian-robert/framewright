"""Things added to a picture: backgrounds, frames, text, shapes, logos, layouts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import ValidationError

from ..core.color import is_color, parse_color
from ..core.errors import UserError
from ..core.model import Clip, ShapeSpec, TextSpec, Transform, explain
from .base import Pic, blend, draw_clip, gauss, lin, over, scale_to, srgb
from .schema import REQUIRED, E, N, T, step

# --------------------------------------------------------------------------- backgrounds


def gradient(p: Pic, w: int, h: int, colors: list[Any], angle: float, kind: str = "linear") -> np.ndarray:
    """Smooth float gradient, mixed in OKLab. angle 90 = top to bottom."""
    from .base import oklab, unoklab

    c = np.array([p.ink(x) for x in colors], np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x + 0.5) / w, (y + 0.5) / h
    if kind == "radial":
        t = np.hypot((x - 0.5) * w, (y - 0.5) * h) / (0.5 * math.hypot(w, h))
    else:
        dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        t = ((x - 0.5) * dx + (y - 0.5) * dy) / (abs(dx) + abs(dy)) + 0.5
    st = np.linspace(0, 1, len(c))
    lab = oklab(c[:, :3])
    out = np.dstack([np.interp(t, st, lab[:, i]) for i in range(3)]).astype(np.float32)
    return np.dstack([unoklab(out), np.interp(t, st, c[:, 3])]).astype(np.float32)


def backdrop(p: Pic, what: Any, w: int, h: int, at: tuple[int, int] | None = None, angle: float = 90) -> np.ndarray:
    """A w x h background: colour, gradient, picture, or made from the photo itself."""
    if isinstance(what, dict):
        if what.get("colors"):
            return gradient(p, w, h, what["colors"], float(what.get("angle", angle)), what.get("type", "linear"))
        what = what.get("color") or what.get("path") or what.get("image")
    if isinstance(what, (list, tuple)):
        if len(what) in (3, 4) and all(isinstance(x, (int, float)) for x in what):
            return _flat(p.ink(what), w, h)
        if len(what) < 2:
            raise UserError(f"A gradient needs at least 2 colours, got {what!r}")
        return gradient(p, w, h, list(what), angle)
    if what in (None, "transparent", "none"):
        return np.zeros((h, w, 4), np.float32)
    s = str(what)
    if s == "auto":
        a = p.a
        e = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        return _flat([*np.median(e[:, :3], 0), 1.0], w, h)
    if s in ("blur", "mirror"):
        f = max(w / p.w, h / p.h)
        if s == "blur":
            g = min(1.0, 900 / max(w, h))
            a = scale_to(p.a, max(1, round(p.w * f * g)), max(1, round(p.h * f * g)))
            W, H = round(w * g), round(h * g)
            y, x = (a.shape[0] - H) // 2, (a.shape[1] - W) // 2
            a = gauss(a[y : y + H, x : x + W, :3], min(W, H) * 0.05)
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
            return np.dstack([srgb(lin(a) * 0.8), np.ones((h, w), np.float32)])
        x, y = at or ((w - p.w) // 2, (h - p.h) // 2)
        iy, ix = np.abs((np.arange(h) - y) % (2 * p.h)), np.abs((np.arange(w) - x) % (2 * p.w))
        iy, ix = np.where(iy >= p.h, 2 * p.h - 1 - iy, iy), np.where(ix >= p.w, 2 * p.w - 1 - ix, ix)
        return p.a[iy][:, ix].copy()
    if is_color(s):
        return _flat(p.ink(s), w, h)
    f2 = Path(s).expanduser()
    if f2.is_file():
        from .files import read

        a = read(p.eng, f2, space=p.space).a
        f = max(w / a.shape[1], h / a.shape[0])
        a = scale_to(a, max(w, round(a.shape[1] * f)), max(h, round(a.shape[0] * f)))
        y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
        return a[y : y + h, x : x + w].copy()
    raise UserError(f"Not a background: {what!r}", "Use a colour, a list of gradient colours, a picture path, 'blur', 'mirror' or 'transparent'")


def _flat(c: Any, w: int, h: int) -> np.ndarray:
    return np.full((h, w, 4), np.array(c, np.float32), np.float32)


def grow(p: Pic, spec: Any, params: dict[str, Any]) -> None:
    """Room around a cut-out for effects that reach outside, such as glows and shadows."""
    from ..core.model import Effect
    from ..render.compositor import Renderer
    from .base import _ctx

    e = Effect(type=spec.id, params=params)
    n = math.ceil(Renderer.expand(_Bare(), spec, e, _ctx(p.w, p.h, p.k)) * p.k)  # type: ignore[arg-type]
    n = min(n, max(p.w, p.h))
    if n > 0:
        p.a = np.pad(p.a, ((n, n), (n, n), (0, 0)))


class _Bare:
    def params(self, spec: Any, given: dict[str, Any], ctx: Any, raw: bool = False) -> dict[str, Any]:
        from ..render.registry import resolve_params

        return {k: v for k, v in resolve_params(spec, given).items() if isinstance(v, (int, float))}


# --------------------------------------------------------------------------- placing

PLACES = {
    "top_left": (0.0, 0.0), "top": (0.5, 0.0), "top_right": (1.0, 0.0), "left": (0.0, 0.5), "center": (0.5, 0.5), "right": (1.0, 0.5), "bottom_left": (0.0, 1.0), "bottom": (0.5, 1.0), "bottom_right": (1.0, 1.0),
}  # fmt: skip


def place(p: Pic, position: Any, margin: float) -> tuple[Transform, tuple[float, float]]:
    """Named corner with a margin (share of the short side), or a point the layer is centred on. In reference px."""
    if isinstance(position, str):
        q = PLACES.get(position.lower().replace("-", "_").replace(" ", "_").replace("centre", "center"))
        if q is None:
            raise UserError(f"position: {position!r}", f"Use {', '.join(PLACES)} or [x, y]")
        g = margin * min(p.w, p.h)
        x, y = q[0] * p.w + g * (1 - 2 * q[0]), q[1] * p.h + g * (1 - 2 * q[1])
        return Transform(x=x / p.k, y=y / p.k, anchor=[q[0], q[1]]), (x, y)
    x, y = p.points([position], "position")[0]
    return Transform(x=float(x) / p.k, y=float(y) / p.k), (float(x), float(y))


LAYER = {
    "position": T("any", "center", desc="center, top, bottom_right... or [x, y] of its centre"), "margin": N(0.05, 0, 0.5, "distance to the edge, share of the short side"),
    "rotation": N(0, -360, 360), "opacity": N(1, 0, 1), "blend": T("str", "normal"), "effects": T("list", [], desc="[{type, params}]"),
}  # fmt: skip


def _clip(p: Pic, o: dict[str, Any], **kw: Any) -> Clip:
    from ..render.compositor import blend_id

    tf, _ = place(p, o["position"], o["margin"])
    tf.rotation = o["rotation"]
    blend_id(o["blend"])
    try:
        return Clip.model_validate({"transform": tf.model_dump(), "opacity": o["opacity"], "blend": o["blend"], "effects": o["effects"], **kw})
    except ValidationError as e:
        raise UserError(explain(e)) from None


TEXT_FIELDS = set(TextSpec.model_fields) - {"text", "counter", "typewriter", "texture"}


@step("text", "add", "Text with every TextSpec field: font, weight, size, color, gradient, strokes, shadows, glow, box, spans, curve... (help topic text). Sizes are for a 1080 px short side and scale", {
    "text": T("str", REQUIRED), **LAYER, "texture": T("str", desc="picture shown through the letters"),
}, open=lambda k: k in TEXT_FIELDS, alias={"at": "position", "colour": "color"})  # fmt: skip
def text(p: Pic, o: dict[str, Any]) -> str:
    from ..media.probe import probe

    spec = {k: v for k, v in o.items() if k in TEXT_FIELDS}
    try:
        t = TextSpec.model_validate({"text": o["text"], "size": 84, **spec})
    except ValidationError as e:
        raise UserError(f"text: {explain(e)}", f"Fields: {', '.join(sorted(TEXT_FIELDS))}") from None
    if isinstance(t.size, str) and t.size.endswith("%"):
        t.size = float(t.size[:-1]) / 100 * p.h / p.k
    assets = {}
    if o["texture"]:
        a = probe(o["texture"])
        assets[a.id] = a
        t.texture = a.id
    c = _clip(p, o, kind="text", text=t.model_dump())
    draw_clip(p, c, assets)
    from ..render import text as rt
    from .base import _ctx

    ctx = _ctx(p.w, p.h, p.k)
    lay = rt.layout_text(t, ctx)
    s = f"text {o['text'][:40]!r} {lay.w * p.k:.0f}x{lay.h * p.k:.0f} px at {o['position']}"
    if lay.w * p.k > p.w or lay.h * p.k > p.h:
        s += "; it is larger than the picture (use a smaller size, or fit: true)"
    return s


SHAPE_FIELDS = set(ShapeSpec.model_fields) - {"shape"}


@step("shape", "add", "A drawn shape with every ShapeSpec field: w, h, fill, gradient, stroke, stroke_width, radius, points...", {"shape": T("str", "rect"), **LAYER}, open=lambda k: k in SHAPE_FIELDS, alias={"type": "shape", "at": "position", "color": "fill"})  # fmt: skip
def shape(p: Pic, o: dict[str, Any]) -> str:
    spec = {k: v for k, v in o.items() if k in SHAPE_FIELDS}
    for k, side in (("w", p.w), ("h", p.h)):
        if isinstance(spec.get(k), str) and spec[k].endswith("%"):
            spec[k] = float(spec[k][:-1]) / 100 * side / p.k
    try:
        s = ShapeSpec.model_validate({"shape": o["shape"], **spec})
    except ValidationError as e:
        raise UserError(f"shape: {explain(e)}", f"Fields: {', '.join(sorted(SHAPE_FIELDS))}") from None
    draw_clip(p, _clip(p, o, kind="shape", shape=s.model_dump()))
    return f"{o['shape']} at {o['position']}"


def layer_image(p: Pic, path: str) -> np.ndarray:
    from .files import read

    f = Path(path).expanduser()
    if f.suffix.lower() == ".svg":
        from ..render.shapes import render_svg, svg_size

        w, h = svg_size(f)
        z = max(1.0, 2048 / max(w, h))
        a = render_svg(str(f), round(w * z), round(h * z)).astype(np.float32) / 255
        a[..., :3] = a[..., :3] / np.maximum(a[..., 3:], 1e-5) * (a[..., 3:] > 0)
        return p.into(a)
    return read(p.eng, f, space=p.space).a


def stamp(p: Pic, img: np.ndarray, cx: float, cy: float, w: float, rot: float, mode: str, opacity: float) -> None:
    """Draw a picture w px wide, centred on a point."""
    h = w * img.shape[0] / img.shape[1]
    s = scale_to(img, max(1, round(w)), max(1, round(h)))
    lay = np.zeros((p.h, p.w, 4), np.float32)
    c, q = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    if abs(rot) < 1e-6:
        x, y = round(cx - s.shape[1] / 2), round(cy - s.shape[0] / 2)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(p.w, x + s.shape[1]), min(p.h, y + s.shape[0])
        if x1 <= x0 or y1 <= y0:
            raise UserError("The layer lies outside the picture")
        lay[y0:y1, x0:x1] = s[y0 - y : y1 - y, x0 - x : x1 - x]
    else:
        from .base import warp

        m = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]) @ np.array([[c, -q, 0], [q, c, 0], [0, 0, 1]]) @ np.array([[1, 0, -s.shape[1] / 2], [0, 1, -s.shape[0] / 2], [0, 0, 1]])
        lay = warp(s, m, p.w, p.h)
    p.a = blend(p.eng, p.a, lay, mode, opacity)


def _centre(p: Pic, position: Any, margin: float, w: float, h: float) -> tuple[float, float]:
    tf, (x, y) = place(p, position, margin)
    ax, ay = tf.anchor if isinstance(position, str) else (0.5, 0.5)
    return x + (0.5 - ax) * w, y + (0.5 - ay) * h


@step("overlay", "add", "Another picture on top", {
    "image": T("str", REQUIRED, desc="path"), "width": N(None, 0.001, 1e5, "share of the picture width, or px"), "fit": E(None, ["cover", "contain", "stretch"], "fill the whole picture"), **{k: v for k, v in LAYER.items() if k != "effects"},
}, alias={"path": "image", "scale": "width", "at": "position"})  # fmt: skip
def overlay(p: Pic, o: dict[str, Any]) -> str:
    from ..render.compositor import blend_id

    blend_id(o["blend"])
    a = layer_image(p, o["image"])
    h, w = a.shape[:2]
    if o["fit"]:
        if o["fit"] == "stretch":
            a = scale_to(a, p.w, p.h)
            p.a = blend(p.eng, p.a, a, o["blend"], o["opacity"])
        else:
            f = (max if o["fit"] == "cover" else min)(p.w / w, p.h / h)
            stamp(p, a, p.w / 2, p.h / 2, w * f, o["rotation"], o["blend"], o["opacity"])
        return f"{Path(o['image']).name} over the whole picture, {o['blend']} at {o['opacity'] * 100:.0f}%"
    W = min(w, p.w * 0.5) if o["width"] is None else o["width"] * p.w if o["width"] <= 1.5 else o["width"]
    H = W * h / w
    cx, cy = _centre(p, o["position"], o["margin"], W, H)
    stamp(p, a, cx, cy, W, o["rotation"], o["blend"], o["opacity"])
    return f"{Path(o['image']).name} at {W:.0f}x{H:.0f} px, {o['blend']} {o['opacity'] * 100:.0f}%"


@step("watermark", "add", "Logo or name in a corner, or repeated over the whole picture", {
    "image": T("str"), "text": T("str"), "position": T("any", "bottom_right"), "margin": N(0.035, 0, 0.5), "scale": N(0.16, 0.005, 1, "width as a share of the picture"), "opacity": N(0.7, 0, 1),
    "tile": T("bool", False), "rotation": N(None, -360, 360), "color": T("color", "#FFFFFF"), "font": T("str", "Inter"), "gap": N(1, 0, 10, "for tile: space between, times its size"), "blend": T("str", "normal"),
}, alias={"tiled": "tile", "size": "scale", "path": "image"})  # fmt: skip
def watermark(p: Pic, o: dict[str, Any]) -> str:
    if bool(o["image"]) == bool(o["text"]):
        raise UserError("watermark needs 'image' or 'text'")
    a = layer_image(p, o["image"]) if o["image"] else _word(p, o)
    W = o["scale"] * p.w
    H = W * a.shape[0] / a.shape[1]
    if o["tile"]:
        rot = -28.0 if o["rotation"] is None else o["rotation"]
        s = scale_to(a, max(1, round(W)), max(1, round(H)))
        sx, sy = round(W * (1 + 0.55 * o["gap"])), round(H * (1 + 1.6 * o["gap"]) + W * 0.12)
        d = int(math.hypot(p.w, p.h)) + 2 * max(sx, sy)
        big = np.zeros((d, d, 4), np.float32)
        for j, y in enumerate(range(0, d - s.shape[0], max(8, sy))):
            for x in range(0 if j % 2 else sx // 2, d - s.shape[1], max(8, sx)):
                big[y : y + s.shape[0], x : x + s.shape[1]] = s
        from .base import warp

        c, q = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        m = np.array([[1, 0, p.w / 2], [0, 1, p.h / 2], [0, 0, 1]]) @ np.array([[c, -q, 0], [q, c, 0], [0, 0, 1]]) @ np.array([[1, 0, -d / 2], [0, 1, -d / 2], [0, 0, 1]])
        p.a = blend(p.eng, p.a, warp(big, m, p.w, p.h), o["blend"], o["opacity"])
        return f"watermark tiled every {sx} px at {o['opacity'] * 100:.0f}%"
    cx, cy = _centre(p, o["position"], o["margin"], W, H)
    stamp(p, a, cx, cy, W, o["rotation"] or 0, o["blend"], o["opacity"])
    return f"watermark {W:.0f}x{H:.0f} px, {o['position']}, {o['opacity'] * 100:.0f}%"


def _word(p: Pic, o: dict[str, Any]) -> np.ndarray:
    from ..render.text import render_text
    from .base import _ctx

    dark = parse_color(o["color"])[0] + parse_color(o["color"])[1] > 1.0
    t = TextSpec(text=o["text"], font=o["font"], weight=600, size=100, color=o["color"], max_width=None, shadows=[{"color": "#00000066" if dark else "#FFFFFF55", "blur": 10, "dy": 2}])  # type: ignore[list-item]
    k = max(0.2, o["scale"] * p.w / (len(o["text"]) * 55))
    a, _, _, _ = render_text(t, _ctx(p.w, p.h, p.k), k)
    b = a.astype(np.float32) / 255
    b[..., :3] = b[..., :3] / np.maximum(b[..., 3:], 1e-5) * (b[..., 3:] > 0)
    return p.into(b)


# --------------------------------------------------------------------------- frames


@step("frame", "add", "A border, mat or instant-film frame", {
    "width": N(0.03, 0, 1, "share of the short side"), "color": T("color", "#FFFFFF"), "style": E("solid", ["solid", "double", "polaroid", "inner", "film"]), "color2": T("color", "#111111"), "radius": N(0, 0, 0.5, "round the picture inside"),
}, alias={"size": "width"})  # fmt: skip
def frame(p: Pic, o: dict[str, Any]) -> str:
    side = min(p.w, p.h)
    n = max(1, round(o["width"] * side)) if o["width"] else 0
    c, c2 = p.ink(o["color"]), p.ink(o["color2"])
    if o["radius"]:
        p.a = _round(p.a, o["radius"] * side)
    a = p.a
    if o["style"] == "inner":
        d = round(n * 1.2)
        b = a.copy()
        t = max(1, n // 5)
        line = np.zeros((p.h, p.w), np.float32)
        line[d : p.h - d, d : p.w - d] = 1
        line[d + t : p.h - d - t, d + t : p.w - d - t] = 0
        b[..., :3] += (c[:3] - b[..., :3]) * (line * c[3])[..., None]
        p.a = b
        return f"inner line {t} px wide"
    l_, t_, r_, b_ = n, n, n, n
    if o["style"] == "polaroid":
        n = max(n, round(0.06 * side))
        l_ = t_ = r_ = n
        b_ = round(n * 3.6)
    elif o["style"] == "film":
        t_ = b_ = max(n, round(side * 0.11))
        l_ = r_ = 0
        c = np.array([0.03, 0.03, 0.03, 1], np.float32)
    out = np.full((p.h + t_ + b_, p.w + l_ + r_, 4), c, np.float32)
    if o["style"] == "double":
        i = max(1, n // 6)
        out[t_ - 2 * i : p.h + t_ + 2 * i, l_ - 2 * i : p.w + l_ + 2 * i] = c2
        out[t_ - i : p.h + t_ + i, l_ - i : p.w + l_ + i] = c
    out[t_ : t_ + p.h, l_ : l_ + p.w] = over(out[t_ : t_ + p.h, l_ : l_ + p.w], a)
    if o["style"] == "film":
        hh, gap = t_ * 0.42, t_ * 0.62
        cols = int(out.shape[1] // gap)
        holes = np.zeros(out.shape[:2], np.uint8)
        for i in range(cols + 1):
            for y in (t_ / 2, out.shape[0] - b_ / 2):
                x = i * gap + gap * 0.5
                cv2.rectangle(holes, (round(x - hh * 0.36), round(y - hh / 2)), (round(x + hh * 0.36), round(y + hh / 2)), 255, -1, cv2.LINE_AA)
        out[..., :3] += (np.array([0.93, 0.93, 0.91], np.float32) - out[..., :3]) * (gauss(holes.astype(np.float32) / 255, max(0.5, hh * 0.05)))[..., None]
    p.a = out
    return f"{o['style']} frame, now {p.w}x{p.h}"


def _round(a: np.ndarray, r: float) -> np.ndarray:
    h, w = a.shape[:2]
    r = min(r, min(w, h) / 2)
    y, x = np.ogrid[0:h, 0:w]
    q = np.maximum(np.abs(x + 0.5 - w / 2) - (w / 2 - r), 0), np.maximum(np.abs(y + 0.5 - h / 2) - (h / 2 - r), 0)
    # a slightly squared corner, which reads as smoother than a plain arc
    d = (q[0] ** 2.4 + q[1] ** 2.4) ** (1 / 2.4) - r
    m = np.clip(0.5 - d, 0, 1).astype(np.float32)
    return np.dstack([a[..., :3], a[..., 3] * m])


@step("rounded", "add", "Rounded corners (transparent outside)", {"radius": N(0.06, 0, 5000, "share of the short side (0.5 = circle on a square), or px")})
def rounded(p: Pic, o: dict[str, Any]) -> str:
    r = o["radius"] * min(p.w, p.h) if o["radius"] <= 1 else o["radius"]
    p.a = _round(p.a, r)
    return f"corners rounded by {r:.0f} px"


@step("shadow", "add", "Drop shadow behind a cut-out or a rounded picture; makes room for itself", {
    "color": T("color", "#000000"), "opacity": N(0.35, 0, 1), "blur": N(40, 0, 1000), "distance": N(16, 0, 1000), "angle": N(90, -360, 360, "90 = straight down"), "spread": N(0, -200, 200), "expand": T("bool", True, desc="enlarge the picture so it is not cut off"),
})  # fmt: skip
def shadow(p: Pic, o: dict[str, Any]) -> str:
    k = p.k
    dx, dy = math.cos(math.radians(o["angle"])) * o["distance"] * k, math.sin(math.radians(o["angle"])) * o["distance"] * k
    bl = o["blur"] * k
    a = p.a
    solid = a[..., 3].min() > 0.99
    if o["expand"] or solid:
        l_, r_, t_, b_ = (max(0, math.ceil(bl * 1.3 + v)) for v in (-dx, dx, -dy, dy))
        a = np.pad(a, ((t_, b_), (l_, r_), (0, 0)))
    m = a[..., 3]
    if o["spread"]:
        n = 2 * round(abs(o["spread"]) * k) + 1
        m = (cv2.dilate if o["spread"] > 0 else cv2.erode)(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    m = cv2.warpAffine(m, np.array([[1, 0, dx], [0, 1, dy]], np.float64), (a.shape[1], a.shape[0]))
    m = gauss(m, bl / 2)
    c = p.ink(o["color"])
    s = np.dstack([np.broadcast_to(c[:3], (*m.shape, 3)), np.clip(m * o["opacity"] * c[3], 0, 1)]).astype(np.float32)
    p.a = over(s, a)
    return f"shadow {o['opacity'] * 100:.0f}%, now {p.w}x{p.h}"


@step("background_fill", "add", "Put a colour, gradient or picture behind transparent areas", {"fill": T("any", REQUIRED, desc="colour, gradient list, picture path or 'blur'"), "angle": N(90, -360, 360)}, alias={"color": "fill", "with": "fill"})
def background_fill(p: Pic, o: dict[str, Any]) -> str:
    if p.a[..., 3].min() > 0.999:
        return "the picture has no transparent areas, nothing to fill"
    p.a = over(backdrop(p, o["fill"], p.w, p.h, None, o["angle"]), p.a)
    return "transparent areas filled"


# --------------------------------------------------------------------------- memes, before/after, collages


@step("meme", "add", "Classic captions at the top and bottom", {"top": T("str", ""), "bottom": T("str", ""), "size": N(110, 10, 1000), "font": T("str", "Anton"), "color": T("color", "#FFFFFF")})
def meme(p: Pic, o: dict[str, Any]) -> str:
    if not o["top"] and not o["bottom"]:
        raise UserError("meme needs 'top' or 'bottom' text")
    for s, y in ((o["top"], "top"), (o["bottom"], "bottom")):
        if s:
            spec = TextSpec(text=s, font=o["font"], size=o["size"], color=o["color"], case="upper", max_width="94%", max_height="34%", fit=True, line_height=1.04, strokes=[{"color": "#000000", "width": o["size"] * 0.075}])  # type: ignore[list-item]
            tf, _ = place(p, y, 0.03)
            draw_clip(p, Clip(kind="text", text=spec, transform=tf))
    return "captions added"


@step("before_after", "add", "The original next to the edited picture", {"style": E("side", ["side", "stacked", "split", "diagonal"]), "labels": T("bool", True), "gap": N(0.008, 0, 0.2)}, alias={"layout": "style"})  # fmt: skip
def before_after(p: Pic, o: dict[str, Any]) -> str:
    from .files import read

    b = p.a
    a = p.covered if p.covered is not None else read(p.eng, p.path, space=p.space).a
    if o["style"] in ("split", "diagonal"):
        r = max(b.shape[1] / a.shape[1], b.shape[0] / a.shape[0])
        a = scale_to(a, max(b.shape[1], round(a.shape[1] * r)), max(b.shape[0], round(a.shape[0] * r)))
        y, x = (a.shape[0] - p.h) // 2, (a.shape[1] - p.w) // 2
        a = a[y : y + p.h, x : x + p.w]
        yy, xx = np.mgrid[0 : p.h, 0 : p.w].astype(np.float32)
        lean = 0.18 if o["style"] == "diagonal" else 0.0
        d = (xx + 0.5 - p.w / 2) + (yy + 0.5 - p.h / 2) * lean
        k = np.clip(d + 0.5, 0, 1)[..., None]
        out = a * (1 - k) + b * k
        t = max(1.0, 2 * p.k)
        ln = np.clip(t + 0.5 - np.abs(d), 0, 1)[..., None]
        out = out * (1 - ln) + ln
        boxes = [(0, 0, p.w // 2, p.h), (p.w // 2, 0, p.w, p.h)]
    else:
        side = o["style"] == "side"
        a = scale_to(a, round(a.shape[1] * p.h / a.shape[0]), p.h) if side else scale_to(a, p.w, round(a.shape[0] * p.w / a.shape[1]))
        g = round(o["gap"] * min(p.w, p.h))
        H, W = (p.h, a.shape[1] + g + p.w) if side else (a.shape[0] + g + p.h, p.w)
        out = np.ones((H, W, 4), np.float32)
        out[: a.shape[0], : a.shape[1]] = a
        x, y = (a.shape[1] + g, 0) if side else (0, a.shape[0] + g)
        out[y : y + p.h, x : x + p.w] = b
        boxes = [(0, 0, a.shape[1], a.shape[0]), (x, y, x + p.w, y + p.h)]
    p.a = out.astype(np.float32)
    if o["labels"]:
        for (x0, y0, _, _), s in zip(boxes, ("Before", "After")):
            t2 = TextSpec(text=s, size=38, weight=600, box={"color": "#000000A0", "pad_x": 18, "pad_y": 9, "radius": 12}, max_width=None)  # type: ignore[arg-type]
            m = 0.028 * min(p.w, p.h)
            draw_clip(p, Clip(kind="text", text=t2, transform=Transform(x=(x0 + m) / p.k, y=(y0 + m) / p.k, anchor=[0, 0])))
    return f"original and result, {o['style']}, {p.w}x{p.h}"


def _cells(n: int, layout: str, cols: int | None, ar: list[float], W: float, H: float | None, gap: float) -> tuple[list[tuple[float, float, float, float]], float]:
    """Cell rectangles and the height of the whole."""
    if layout == "strip":
        h = (W - gap * (n - 1)) / sum(ar)
        x, out = 0.0, []
        for r in ar:
            out.append((x, 0.0, r * h, h))
            x += r * h + gap
        if H and H > h:
            out = [(x, 0.0, w, H) for x, _, w, _ in out]
        return out, H or h
    if layout == "column":
        hs = [W / r for r in ar]
        f = (H - gap * (n - 1)) / sum(hs) if H else 1.0
        y, out = 0.0, []
        for h in hs:
            out.append((0.0, y, W, h * f))
            y += h * f + gap
        return out, y - gap
    if layout == "mosaic":  # rows of equal height that keep each photo's own shape
        target = H or W / math.sqrt(sum(ar) / 1.0) * 0 + (H or W * 0.75)
        best = None
        for rows in range(1, n + 1):
            parts = _split(ar, rows)
            hs = [(W - gap * (len(r) - 1)) / sum(ar[i] for i in r) for r in parts]
            tot = sum(hs) + gap * (rows - 1)
            sc = abs(math.log(tot / target)) + 0.6 * (max(hs) / min(hs) - 1)
            if best is None or sc < best[0]:
                best = (sc, parts, hs, tot)
        assert best
        _, parts, hs, tot = best
        f = (H - gap * (len(hs) - 1)) / sum(hs) if H else 1.0
        cells: list[tuple[float, float, float, float]] = []
        y = 0.0
        for r, h in zip(parts, hs):
            x = 0.0
            for i in r:
                cells.append((x, y, ar[i] * h, h * f))
                x += ar[i] * h + gap
            y += h * f + gap
        return cells, y - gap
    if layout == "hero" and n > 1:
        H = H or W * 0.75
        m = n - 1
        w1 = (W - gap) * (0.66 if m > 1 else 0.5)
        w2 = W - gap - w1
        h2 = (H - gap * (m - 1)) / m
        return [(0.0, 0.0, w1, H), *((w1 + gap, i * (h2 + gap), w2, h2) for i in range(m))], H
    c = cols or (n if n <= 3 and (H is None or W > H * 1.2) else math.ceil(math.sqrt(n)))
    rows = math.ceil(n / c)
    cw = (W - gap * (c - 1)) / c
    med = float(np.exp(np.mean(np.log(ar))))
    ch = (H - gap * (rows - 1)) / rows if H else cw / med
    out = []
    for i in range(n):
        r, q = divmod(i, c)
        last = n - (rows - 1) * c if r == rows - 1 else c
        w = (W - gap * (last - 1)) / last  # a short last row fills the width
        out.append((q * (w + gap), r * (ch + gap), w, ch))
    return out, rows * ch + gap * (rows - 1)


def _split(ar: list[float], rows: int) -> list[list[int]]:
    goal = sum(ar) / rows
    out: list[list[int]] = [[]]
    acc = 0.0
    for i, r in enumerate(ar):
        left, todo = len(ar) - i, rows - len(out)
        if out[-1] and todo > 0 and (acc + r / 2 > goal * len(out) or left <= todo):
            out.append([])
        out[-1].append(i)
        acc += r
    return out


@step("collage", "join", "Several photos in one picture", {
    "layout": E("grid", ["grid", "mosaic", "strip", "column", "hero"], "mosaic keeps each photo's shape"), "columns": T("int", None, 1, 50), "width": T("int", 2400, 64, 16000), "aspect": T("any", desc="shape of the whole"),
    "gap": N(0.012, 0, 0.3, "share of the width"), "margin": N(None, 0, 0.3, "default like gap"), "background": T("any", "#FFFFFF"), "radius": N(0, 0, 0.5, "corners, share of each cell"), "focus": T("any", "subject"), "labels": T("list", desc="one caption per photo"),
}, joins=True, alias={"cols": "columns", "spacing": "gap", "color": "background"})  # fmt: skip
def collage(p: Pic, o: dict[str, Any]) -> str:
    from .geometry import crop_window, ratio

    ps = p.group or [p]
    if len(ps) < 2:
        raise UserError("collage needs at least two photos", 'Pass a list, folder or pattern as "input"')
    if len(ps) > 100:
        raise UserError(f"{len(ps)} photos are too many for one collage (100 at most)")
    if o["labels"] and len(o["labels"]) != len(ps):
        raise UserError(f"collage.labels has {len(o['labels'])} entries for {len(ps)} photos")
    W = float(o["width"])
    gap = o["gap"] * W
    mar = gap if o["margin"] is None else o["margin"] * W
    iw = W - 2 * mar
    ih = W / ratio(o["aspect"], ps[0], "collage.aspect") - 2 * mar if o["aspect"] else None
    cells, hh = _cells(len(ps), o["layout"], o["columns"], [q.w / q.h for q in ps], iw, ih, gap)
    H = round(hh + 2 * mar)
    if H > 16000:
        raise UserError(f"The collage would be {H} px high", "Use more columns or a smaller width")
    out = backdrop(ps[0], o["background"], round(W), H)
    spots = []
    for q, (x, y, w, h) in zip(ps, cells):
        x0, y0, x1, y1 = round(mar + x), round(mar + y), round(mar + x + w), round(mar + y + h)
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        f = min(1.0, max(cw / q.w, ch / q.h) * 1.05)  # find the crop on a copy no larger than needed
        s = Pic(q.eng, scale_to(q.a, max(1, round(q.w * f)), max(1, round(q.h * f))), q.path, space=q.space) if f < 0.9 else q
        if abs(math.log((cw / ch) / (s.w / s.h))) > 0.01:
            (a0, b0, a1, b1), _ = crop_window(s, cw / ch, o["focus"], None)
            t = s.a[b0:b1, a0:a1]
        else:
            t = s.a
        t = scale_to(t, cw, ch)
        if o["radius"]:
            t = _round(t, o["radius"] * min(cw, ch))
        out[y0:y1, x0:x1] = over(out[y0:y1, x0:x1], t)
        spots.append((x0, y1, cw))
    p.a = out
    for (x0, y1, cw), s2 in zip(spots, o["labels"] or []):
        t2 = TextSpec(text=str(s2), size=max(16.0, 0.05 * cw / p.k), weight=600, max_width=cw * 0.9 / p.k, box={"color": "#000000A0", "pad_x": 14, "pad_y": 7, "radius": 10})  # type: ignore[arg-type]
        draw_clip(p, Clip(kind="text", text=t2, transform=Transform(x=(x0 + cw / 2) / p.k, y=(y1 - 0.03 * cw) / p.k, anchor=[0.5, 1])))
    return f"{len(ps)} photos in a {o['layout']}, {p.w}x{p.h}"

