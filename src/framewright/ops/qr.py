"""QR codes as vector clips: drawn here from the module grid, and read back by a real decoder before they are placed."""

from __future__ import annotations

import base64
import hashlib
from typing import Any

import numpy as np

from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import Asset
from ..core.paths import projects_dir
from ..core.timecode import parse_time
from ..media.shown import mark, picture, shown
from . import clips as cl
from .registry import Ed, op

QUIET = 4  # modules of empty border that the standard asks for
CONTRAST = 0.45  # difference in reflected light between modules and background; the standard calls 0.4 fair


def _light(c: tuple[float, float, float, float]) -> float:
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _hex(name: str, v: str) -> tuple[str, float]:
    c = parse_color(v)
    if c[3] < 0.999:
        raise UserError(f"{name} {v} is see-through, and a scanner needs solid colours", "Give a solid colour; the code brings its own background plate")
    return "#" + "".join(f"{round(q * 255):02X}" for q in c[:3]), _light(c)


def _colours(color: str, background: str, eyes: str | None) -> tuple[str, str, str]:
    bg, high = _hex("background", background)
    out = []
    for name, v in (("color", color), ("eye_color", eyes or color)):
        c, low = _hex(name, v)
        if low >= high:
            raise UserError(f"{name} {c} is not darker than the background {bg}: many phones cannot read a light code on a dark ground", f"Swap them (color={bg}, background={c}); put the light plate on your dark design")
        if high - low < CONTRAST:
            raise UserError(f"{name} {c} on {bg} has too little contrast to be scanned ({(high - low) * 100:.0f} %, needs {CONTRAST * 100:.0f} %)", "Use a darker colour for the code or a lighter background")
        out.append(c)
    return out[0], bg, out[1]


def _outline(on: np.ndarray, r: float) -> str:
    """One path around all dark areas, corners rounded by r modules. Areas that only touch at a corner stay apart."""
    n = on.shape[0]
    at = np.pad(on, 1)
    go: dict[tuple[int, int], list[tuple[int, int]]] = {}  # clockwise edges: start -> ends
    for y in range(n):
        for x in range(n):
            if not on[y, x]:
                continue
            for dark, a, b in ((at[y, x + 1], (x, y), (x + 1, y)), (at[y + 1, x + 2], (x + 1, y), (x + 1, y + 1)), (at[y + 2, x + 1], (x + 1, y + 1), (x, y + 1)), (at[y + 1, x], (x, y + 1), (x, y))):
                if not dark:
                    go.setdefault(a, []).append(b)
    out = []
    while go:
        start = next(iter(go))
        loop, was = [start], (0, 0)
        while True:
            p = loop[-1]
            ends = go[p]
            # where two areas touch, turn right and stay with the same one
            q = ends[0] if len(ends) == 1 else next((e for e in ends if (e[0] - p[0], e[1] - p[1]) == (-was[1], was[0])), ends[0])
            ends.remove(q)
            if not ends:
                del go[p]
            was = (q[0] - p[0], q[1] - p[1])
            if q == start:
                break
            loop.append(q)
        corner = []
        for i, p in enumerate(loop):
            a, b = loop[i - 1], loop[(i + 1) % len(loop)]
            u, v = (p[0] - a[0], p[1] - a[1]), (b[0] - p[0], b[1] - p[1])
            if u != v:
                corner.append((p, u, v))
        d = []
        for i, (p, u, v) in enumerate(corner):
            a, b = (p[0] - u[0] * r, p[1] - u[1] * r), (p[0] + v[0] * r, p[1] + v[1] * r)
            d.append(f"{'L' if i else 'M'}{a[0]:g} {a[1]:g}")
            if r > 0:
                d.append(f"A{r:g} {r:g} 0 0 {1 if u[0] * v[1] - u[1] * v[0] > 0 else 0} {b[0]:g} {b[1]:g}")
        out.append("".join(d) + "Z")
    return "".join(out)


def _eyes(n: int) -> tuple[tuple[int, int], ...]:
    return (0, 0), (n - 7, 0), (0, n - 7)


def _box(x: float, y: float, s: float, r: float, fill: str) -> str:
    return f'<rect x="{x:g}" y="{y:g}" width="{s:g}" height="{s:g}" rx="{r:g}" ry="{r:g}" fill="{fill}"/>'


def _picture(ed: Ed, ref: str) -> tuple[str, float]:
    """The logo as an embedded PNG, and its width over its height."""
    import cv2

    a = ed.asset(ref)
    if a.kind in ("svg", "image", "psd"):
        im = picture(shown(ed.doc, a), 1024) * 255
    else:
        raise UserError(f"{a.id} is a {a.kind} file and cannot be a logo", "Use an image or an SVG")
    ok, b = cv2.imencode(".png", np.clip(im[..., [2, 1, 0, 3]] + 0.5, 0, 255).astype(np.uint8))
    assert ok
    return base64.b64encode(b.tobytes()).decode(), a.width / max(1, a.height)


def draw(on: np.ndarray, look: dict[str, Any], logo: tuple[str, float] | None) -> str:
    """The code as SVG, one unit per module."""
    n, q = on.shape[0], look["quiet"]
    r, side = float(look["rounding"]), n + 2 * q
    dark = on.copy()
    for x, y in _eyes(n):
        dark[y : y + 7, x : x + 7] = False
    parts = [_box(0, 0, side, min(look["corner"], q), look["background"]), f'<g transform="translate({q} {q})">']
    hole = 0.0
    if logo:
        hole = look["logo_size"] * n
        c = (np.arange(n) + 0.5) - n / 2
        near = np.abs(c) < hole / 2 + 0.75  # a module that only shows a sliver confuses more than one that is missing
        dark[np.ix_(near, near)] = False
    if look["dots"]:
        parts += [f'<circle cx="{x + 0.5:g}" cy="{y + 0.5:g}" r="0.45" fill="{look["color"]}"/>' for y, x in zip(*np.nonzero(dark), strict=True)]
    else:
        parts.append(f'<path d="{_outline(dark, 0.5 * r)}" fill="{look["color"]}"/>')
    round_ = 1.0 if look["dots"] else r
    for x, y in _eyes(n):
        parts += [_box(x, y, 7, 2.2 * round_, look["eye_color"]), _box(x + 1, y + 1, 5, 1.3 * round_, look["background"]), _box(x + 2, y + 2, 3, 1.1 * round_, look["eye_color"])]
    parts.append("</g>")
    if logo:
        w, h = (hole, hole / logo[1]) if logo[1] >= 1 else (hole * logo[1], hole)
        parts.append(f'<image x="{side / 2 - w / 2:.4f}" y="{side / 2 - h / 2:.4f}" width="{w:.4f}" height="{h:.4f}" href="data:image/png;base64,{logo[0]}"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{side * 16}" height="{side * 16}" viewBox="0 0 {side} {side}">' + "".join(parts) + "</svg>"


def read(img: np.ndarray) -> list[str]:
    """Every QR code a decoder finds in a picture (H x W x 3 or gray, 8 bit)."""
    import zxingcpp

    return [q.text for q in zxingcpp.read_barcodes(np.ascontiguousarray(img), formats=zxingcpp.BarcodeFormats(zxingcpp.BarcodeFormat.QRCode))]


def _make(ed: Ed, look: dict[str, Any]) -> tuple[Asset, dict[str, Any]]:
    import cv2
    import segno

    from ..media.probe import probe
    from ..render.shapes import render_svg

    data = look["data"]
    level = (look["error"] or ("H" if look["logo"] else "M")).upper()
    if level not in ("L", "M", "Q", "H"):
        raise UserError(f"error {look['error']!r} is not a correction level", "L, M, Q or H; a logo needs H")
    if look["logo"] and level != "H":
        raise UserError(f"Error correction {level} cannot replace what a logo covers", "Leave error out: with a logo it is H")
    try:
        code = segno.make_qr(data, error=level, encoding=None if data.isascii() else "utf-8", boost_error=True)
    except segno.DataOverflowError:
        raise UserError(f"{len(data)} characters do not fit in a QR code" + (" with a logo" if look["logo"] else ""), "Use a short link") from None
    on = np.array(code.matrix, np.uint8) > 0
    svg = draw(on, look, _picture(ed, look["logo"]) if look["logo"] else None)
    f = projects_dir() / ed.doc.id / "media" / f"qr-{hashlib.sha1(svg.encode()).hexdigest()[:12]}.svg"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(svg)
    side = on.shape[0] + 2 * look["quiet"]
    im = render_svg(str(f), side * 6, side * 6)[..., :3].astype(np.float32)
    # as a phone sees it across a table: small, a little soft, on a page that is not white
    page = cv2.copyMakeBorder(cv2.GaussianBlur(im, (0, 0), 1.8), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(128, 128, 128)).astype(np.uint8)
    if read(page) != [data]:
        f.unlink()
        raise UserError("A decoder could not read this code back, so it was not added", "Make the logo smaller, use less rounding or stronger colours" if look["logo"] or look["rounding"] or look["dots"] else "Use stronger colours or a shorter text")
    a = next((q for q in ed.doc.assets.values() if q.path == str(f)), None)
    if a is None:
        a = probe(str(f))
        a.name, a.tags = f"QR {data[:40]}", ["qr"]
        a.info = {**a.info, "qr": look}
        if look["logo"]:  # the logo is inside this file from now on
            a.derived_from, a.same_view, a.drawn = look["logo"], False, [mark(c) for c in shown(ed.doc, ed.asset(look["logo"])).covers]
        ed.doc.assets[a.id] = a
    return a, {"modules": int(on.shape[0]), "version": int(code.version), "error_correction": str(code.error)}


@op("clips")
def qr_code(
    ed: Ed, data: str | None = None, at: Any = 0, duration: Any = 5, size: float | None = None, color: str | None = None, background: str | None = None, rounding: float | None = None, dots: bool | None = None,
    eye_color: str | None = None, quiet: int | None = None, corner: float | None = None, logo: str | None = None, logo_size: float | None = None, error: str | None = None, clip: str | None = None,
    track: str | None = None, position: str | None = None, **fields: Any,
) -> dict[str, Any]:  # fmt: skip
    """Add a QR code that phones can scan, as one vector clip that stays sharp at any size. data: a URL, or any text. size: px on the canvas,
    border included (default half the short side). color (dark) on background (light): pairs that cannot be scanned are refused. rounding 0-1
    softens the modules, dots=true draws them as separate dots; eye_color for the three corner marks. quiet: empty border in modules (4 is
    the standard, at least 2); corner: rounded corners of the plate, in modules. logo: image or SVG asset in the middle, logo_size 0.1-0.28 of
    the code; the error correction is raised to match. clip=<id> changes an existing code and keeps its place: give only what is new, logo=""
    takes the logo out. position, x, y, scale, anim_in ... as in add. Every code is read back by a decoder before it is placed."""
    old: dict[str, Any] = {}
    if clip:
        _, c = ed.find(clip)
        if position:
            raise UserError("position places a new code", "Move this one with x and y")
        old = dict(ed.asset(c.asset).info.get("qr") or {}) if c.asset else {}
        if not old:
            raise UserError(f"{c.id} is not a QR code", "Leave clip out to add a new one")
    base = {"data": None, "color": "#000000", "background": "#FFFFFF", "rounding": 0.0, "dots": False, "eye_color": None, "quiet": QUIET, "corner": 1.5, "logo": None, "logo_size": 0.22, "error": None}
    given = {"data": data, "color": color, "background": background, "rounding": rounding, "dots": dots, "eye_color": eye_color, "quiet": quiet, "corner": corner, "logo": logo, "logo_size": logo_size, "error": error}
    look: dict[str, Any] = {**base, **old, **{k: v for k, v in given.items() if v is not None}}
    look["data"] = str(look["data"] or "").strip()
    look["logo"] = ed.asset(look["logo"]).id if look["logo"] else None
    if not look["data"]:
        raise UserError("A QR code needs data", 'For example data="https://example.com/app"')
    if not 0 <= look["rounding"] <= 1:
        raise UserError(f"rounding {look['rounding']:g} is outside 0..1")
    if not 2 <= look["quiet"] <= 20:
        raise UserError(f"quiet={look['quiet']} is outside 2..20", "Scanners find the code by the empty border around it; 4 is the standard")
    if not 0.1 <= look["logo_size"] <= 0.28:
        raise UserError(f"logo_size {look['logo_size']:g} is outside 0.1..0.28", "A larger logo hides more than the error correction can replace")
    mark = look["eye_color"]
    look["color"], look["background"], look["eye_color"] = _colours(look["color"], look["background"], mark)
    a, facts = _make(ed, look)
    a.info["qr"]["eye_color"] = mark  # follows color again when only color changes
    side = facts["modules"] + 2 * look["quiet"]
    if clip:
        t, c = ed.find(clip)
        c.asset = a.id
        ed.touched.append(c.id)
        out = {"clip": c.id, "track": t.id, "start": c.start, "end": round(c.end, 3)}
        if size:
            c.size = [float(size), float(size)]
        if fields:
            cl.set(ed, c.id, fields)
    else:
        px = float(size or round(min(ed.seq.width, ed.seq.height) / 2))
        out = cl.add(ed, asset=a.id, at=at, duration=duration, track=track, position=position, size=[px, px], name="QR code", **fields)
    c = ed.find(out["clip"])[1]
    wide = c.size[0] if isinstance(c.size, list) and isinstance(c.size[0], (int, float)) else min(ed.seq.width, ed.seq.height)
    scale = c.transform.scale if isinstance(c.transform.scale, (int, float)) else 1.0
    module = float(wide) * scale / side
    need = 6 * min(ed.seq.width, ed.seq.height) / 1080
    if module < need:
        ed.warn(f"One module is only {module:.1f} px wide: make the code at least {int(np.ceil(need * side / scale))} px or shorten the text, or phones may not read it after compression")
    if ed.doc.kind == "video" and c.duration < parse_time(4, ed.fps):
        ed.warn(f"The code is on screen for {c.duration:.1f} s; people need about 4 s or more to take out a phone and scan")
    return {**out, "data": look["data"][:200], **facts, "module_px": round(module, 1), "read_back": "ok"}
