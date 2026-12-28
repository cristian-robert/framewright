"""App icons from one mark: iOS, Android, web, Google Play and splash screens, named and laid out as Xcode, Android and browsers expect them."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skia

from ..core.color import RGBA, parse_color, to_hex
from ..core.errors import UserError
from . import draw as dr
from .draw import Raster, Style, block, paint
from .files import Ledger
from .palette import INK, WHITE, contrast, luminance, oklch, shade

DENSITIES = {"mdpi": 1.0, "hdpi": 1.5, "xhdpi": 2.0, "xxhdpi": 3.0, "xxxhdpi": 4.0}
SAFE_ANDROID = 33 / 108  # radius of the area no mask cuts, times the layer
SAFE_WEB = 0.40
SEEN = 72 / 108  # the part of an Android layer a launcher shows
OPTIONS = {
    "background": "one colour, or two for a gradient from top to bottom", "dark_background": "splash screen in the dark, default a dark shade", "scale": "size of the mark, 1 = the usual; larger may leave the safe zone",
    "name": "name of the app, for the web manifest", "small": "a simpler mark for 48 px and below (asset or file)", "monochrome": "a mark in one colour for themed icons (asset or file)", "for": "list of ios, android, play, web, splash", "replace": "write over files that are not from Framewright",
}  # fmt: skip
PARTS = ("ios", "android", "play", "web", "splash")


@dataclass
class Mark:
    """The drawing itself, cut to its ink. draw(px) gives it with its longer side px long, premultiplied RGBA8."""

    draw: Callable[[int], np.ndarray]
    w: int
    h: int
    centre: tuple[float, float]  # where the middle of the icon goes, in shares of the cut-out
    radius: float  # from there to the farthest ink, times the longer side
    color: RGBA
    tones: float  # how much the brightness inside the mark varies
    vector: Path | None = None
    box: tuple[float, float, float, float] = (0, 0, 1, 1)  # of the ink in the original, shares
    ground: RGBA | None = None  # the plain colour the mark stood on
    art: np.ndarray | None = None  # a full picture without a mark of its own
    notes: list[str] = field(default_factory=list)


def _premul(a: np.ndarray) -> np.ndarray:
    f = a.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255
    return (f + 0.5).astype(np.uint8)


def _resized(a: np.ndarray, w: int, h: int) -> np.ndarray:
    how = cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC
    out = cv2.resize(a, (max(1, w), max(1, h)), interpolation=how)
    out[..., :3] = np.minimum(out[..., :3], out[..., 3:])
    return out


def _lift(a: np.ndarray) -> tuple[np.ndarray, RGBA] | None:
    """A mark on a plain colour, freed from it. None when the border is not plain."""
    h, w = a.shape[:2]
    m = max(2, round(0.01 * min(h, w)))
    edge = np.concatenate([a[:m].reshape(-1, 4), a[-m:].reshape(-1, 4), a[:, :m].reshape(-1, 4), a[:, -m:].reshape(-1, 4)])[:, :3].astype(np.float32)
    ground = np.median(edge, 0)
    if np.percentile(np.abs(edge - ground).max(1), 96) > 14:
        return None
    far = np.abs(a[..., :3].astype(np.float32) - ground).max(2)
    near = (far < 26).astype(np.uint8)
    pad = cv2.copyMakeBorder(near, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    n, lab = cv2.connectedComponents(pad, connectivity=4)
    del n
    outside = (lab == lab[0, 0])[1:-1, 1:-1]
    if outside.mean() > 0.995 or outside.mean() < 0.02:
        return None
    soft = cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    alpha = np.where(outside, np.clip((far - 6) / 90, 0, 1), np.where(soft, np.clip(far / 90, 0, 1), 1.0))
    alpha[outside & (far < 8)] = 0
    rgb = np.where(alpha[..., None] > 0.02, (a[..., :3] - (1 - alpha[..., None]) * ground) / np.maximum(alpha[..., None], 0.02), 0)
    out = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
    r, g, b = (float(v) / 255 for v in ground)
    return out, (r, g, b, 1.0)


def read_mark(path: Path) -> Mark:
    """From an SVG, a picture with transparency, or a picture on a plain colour."""
    from .store import load

    if not path.exists():
        raise UserError(f"File not found: {path}", "mark is an asset of the project or a file: .svg is best, or a PNG of 1024 px or more with a transparent background")
    vector = path if path.suffix.lower() == ".svg" else None
    ground: RGBA | None = None
    notes: list[str] = []
    a = load(path)
    if a[..., 3].min() > 250:
        freed = _lift(a)
        if freed is None:
            m = Mark(lambda px: _premul(_resized(a, px, round(px * a.shape[0] / a.shape[1]))), a.shape[1], a.shape[0], (0.5, 0.5), 0.71, WHITE, 1.0, art=a)
            m.notes.append("the picture fills its frame and has no transparent background, so it is used whole: Android can only show it cut, and there is no themed icon. A mark on a transparent background gives better icons")
            return m
        a, ground = freed
        vector = None
        notes.append(f"the mark was freed from its plain background {to_hex(ground)}, which is now the background of the icons")
    ink = a[..., 3] > 12
    if not ink.any():
        raise UserError(f"{path.name} is empty")
    ys, xs = np.nonzero(ink)
    H, W = a.shape[:2]
    x0, x1, y0, y1 = max(0, int(xs.min()) - 1), min(W, int(xs.max()) + 2), max(0, int(ys.min()) - 1), min(H, int(ys.max()) + 2)
    cut = a[y0:y1, x0:x1]
    w, h = x1 - x0, y1 - y0
    long = max(w, h)
    pts = cv2.findContours((cut[..., 3] > 12).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    rim = np.concatenate(pts).reshape(-1, 2).astype(np.float32)
    (cx, cy), _ = cv2.minEnclosingCircle(rim)
    cx, cy = (cx + w / 2) / 2, (cy + h / 2) / 2  # a circle around a pear hangs low, its box stands high: half way looks centred
    r = float(np.hypot(rim[:, 0] - cx, rim[:, 1] - cy).max())
    heavy = cut[..., 3] > 128
    rgb = cut[..., :3][heavy].astype(np.float32) / 255 if heavy.any() else cut[..., :3].reshape(-1, 3).astype(np.float32) / 255
    mean = rgb.mean(0)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    box = (x0 / W, y0 / H, x1 / W, y1 / H)
    if vector:
        from ..render.shapes import render_svg, svg_size

        nw, nh = svg_size(vector)

        def drawn(px: int) -> np.ndarray:
            k = px / max((box[2] - box[0]) * nw, (box[3] - box[1]) * nh)
            big = render_svg(str(vector), max(1, round(nw * k)), max(1, round(nh * k)))
            bh, bw = big.shape[:2]
            return big[round(box[1] * bh) : round(box[3] * bh), round(box[0] * bw) : round(box[2] * bw)].copy()
    else:
        pre = _premul(cut)

        def drawn(px: int) -> np.ndarray:
            return _resized(pre, round(w * px / long), round(h * px / long))

        if long < 660:
            notes.append(f"the mark is only {w}x{h} px and is enlarged for the 1024 px icon, so its edges are soft; an SVG or a picture of 1024 px is better")
    return Mark(drawn, w, h, (cx / w, cy / h), r / long, (float(mean[0]), float(mean[1]), float(mean[2]), 1.0), float(lum.std()), vector, box, ground, None, notes)


# --------------------------------------------------------------------------- composing


def tile(m: Mark, size: int, share: float, ground: list[RGBA] | None, *, tint: RGBA | None = None, gray: bool = False, mono: bool = False) -> np.ndarray:
    """A square with the mark in its middle. share: longer side of the mark, times the square. Premultiplied RGBA8."""
    if size < 200:  # whole pixels are too coarse to place a small mark; drawn large and reduced it sits where it belongs
        return _resized(tile(m, size * 8, share, ground, tint=tint, gray=gray, mono=mono), size, size)
    r = Raster(size, size)
    if ground:
        dr.fill(r.canvas, size, size, ground)
    a = r.done()
    if m.art is not None:
        k = size / min(m.art.shape[:2])
        big = _resized(_premul(m.art), round(m.art.shape[1] * k), round(m.art.shape[0] * k))
        y, x = (big.shape[0] - size) // 2, (big.shape[1] - size) // 2
        return big[y : y + size, x : x + size].copy()
    px = max(1, round(share * size))
    g = m.draw(px)
    f = g.astype(np.float32) / 255
    if gray or mono:
        with np.errstate(invalid="ignore", divide="ignore"):
            lum = np.where(f[..., 3] > 0.004, (f[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)) / np.maximum(f[..., 3], 0.004), 0)
        solid = f[..., 3] > 0.5
        v = np.ones_like(lum)
        if m.tones > 0.09 and solid.any():
            lo, hi = np.percentile(lum[solid], [4, 96])
            v = np.clip((lum - lo) / max(1e-3, hi - lo), 0, 1)
            if np.median(v[solid]) < 0.5:  # the larger part of the mark becomes the bright one
                v = 1 - v
            v = 0.42 + 0.58 * v
        q = f[..., 3] * v
        f = np.dstack([q, q, q, q if mono else f[..., 3]])
    elif tint:
        f = np.dstack([f[..., 3:] * np.array(tint[:3], np.float32), f[..., 3:]])
    h, w = f.shape[:2]
    x, y = round(size / 2 - m.centre[0] * w), round(size / 2 - m.centre[1] * h)
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(size, x + w), min(size, y + h)
    part = f[Y0 - y : Y1 - y, X0 - x : X1 - x]
    under = a[Y0:Y1, X0:X1].astype(np.float32) / 255
    a[Y0:Y1, X0:X1] = ((part + under * (1 - part[..., 3:])) * 255 + 0.5).clip(0, 255).astype(np.uint8)
    return a


def shaped(a: np.ndarray, shape: str) -> np.ndarray:
    """The picture cut by a launcher's or the system's mask."""
    n = a.shape[0]
    r = Raster(n, n)
    p = skia.Path()
    if shape == "circle":
        p.addCircle(n / 2, n / 2, n / 2)
    elif shape == "squircle":  # the continuous corner of iOS, near enough: a superellipse
        t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        e = 2 / 5.0
        xs = n / 2 * (1 + np.sign(np.cos(t)) * np.abs(np.cos(t)) ** e)
        ys = n / 2 * (1 + np.sign(np.sin(t)) * np.abs(np.sin(t)) ** e)
        p.addPoly([skia.Point(float(x), float(y)) for x, y in zip(xs, ys)], True)
    elif shape == "teardrop":
        rr = skia.RRect()
        rr.setRectRadii(skia.Rect.MakeWH(n, n), [skia.Point(n / 2, n / 2), skia.Point(n / 2, n / 2), skia.Point(0.1 * n, 0.1 * n), skia.Point(n / 2, n / 2)])
        p.addRRect(rr)
    else:
        p.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeWH(n, n), 0.22 * n, 0.22 * n))
    r.canvas.clipPath(p, True)
    r.canvas.drawImage(skia.Image.fromarray(np.ascontiguousarray(a), skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType), 0, 0)
    return r.done()


def outside(layer: np.ndarray, radius: float) -> float:
    """Share of the ink that lies beyond a circle around the middle."""
    n = layer.shape[0]
    a = layer[..., 3].astype(np.float32) / 255
    yy, xx = np.mgrid[0:n, 0:n]
    far = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) > radius * n + 0.75
    return float((a * far).sum() / max(1e-6, a.sum()))


def readable(tile_at: Callable[[int], np.ndarray], px: int = 16) -> float:
    """How much of the drawing survives at this size: 1 = all, below 0.8 it turns to mush. Compares the picture with itself after shrinking."""
    n = 256
    gray = lambda a: a[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)  # noqa: E731
    want = cv2.GaussianBlur(gray(tile_at(n)), (0, 0), n / px * 0.18)
    got = cv2.resize(gray(tile_at(px)), (n, n), interpolation=cv2.INTER_CUBIC)
    m = round(0.12 * n)
    x, y = want[m:-m, m:-m].ravel(), got[m:-m, m:-m].ravel()
    if x.std() < 1:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _straight(a: np.ndarray) -> np.ndarray:
    f = a.astype(np.float32)
    f[..., :3] = np.divide(f[..., :3] * 255, f[..., 3:], out=np.zeros_like(f[..., :3]), where=f[..., 3:] > 0)
    return (f + 0.5).clip(0, 255).astype(np.uint8)


def _png(a: np.ndarray, f: Path, alpha: bool) -> None:
    from PIL import Image

    f.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(_straight(a), "RGBA")
    (im if alpha else im.convert("RGB")).save(f, optimize=max(a.shape[:2]) <= 1024)


def make(mark: Path, folder: Path, options: dict[str, Any], brand: Any = None, resolve: Callable[[Any], Path] = lambda v: Path(str(v)).expanduser()) -> dict[str, Any]:
    if bad := set(options) - set(OPTIONS):
        raise UserError(f"Unknown option {', '.join(sorted(bad))}", "; ".join(f"{k}: {v}" for k, v in OPTIONS.items()))
    want = options.get("for") or list(PARTS)
    want = [want] if isinstance(want, str) else list(want)
    if bad := set(want) - set(PARTS):
        raise UserError(f"options.for: unknown {', '.join(sorted(bad))}", ", ".join(PARTS))
    m = read_mark(mark)
    small = read_mark(resolve(options["small"])) if options.get("small") else m
    mono = read_mark(resolve(options["monochrome"])) if options.get("monochrome") else m
    notes = list(m.notes)
    grounds = _ground(m, options.get("background"), brand)
    dark = parse_color(options["dark_background"]) if options.get("dark_background") else shade(grounds[0], 0.17, 0.03) if oklch(grounds[0])[1] > 0.03 else parse_color("#121316")
    scale = float(options.get("scale") or 1)
    if not 0.2 <= scale <= 2:
        raise UserError(f"scale {scale:g} is out of range", "0.2 to 2, 1 is the usual size")
    share = min(0.66, 0.74 / (2 * m.radius)) * scale  # of the square people see
    adaptive = min(0.66, 0.985 * 2 * SAFE_ANDROID / SEEN / (2 * m.radius), 0.90) * scale if m.art is None else 1.0
    layer = lambda q, px, **k: tile(q, px, adaptive * SEEN, None, **k)  # noqa: E731
    files: dict[str, Callable[[Path], None]] = {}
    png = lambda rel, a, alpha: files.__setitem__(rel, lambda f, a=a, alpha=alpha: _png(a(), f, alpha))  # noqa: E731
    text = lambda rel, s: files.__setitem__(rel, lambda f, s=s: (f.parent.mkdir(parents=True, exist_ok=True), f.write_text(s))[0])  # noqa: E731
    warnings: list[str] = []
    night = _for_dark(m)

    if "ios" in want:
        at = "ios/AppIcon.appiconset"
        png(f"{at}/AppIcon.png", lambda: tile(m, 1024, share, grounds), False)
        rows: list[dict[str, Any]] = [{"filename": "AppIcon.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"}]
        if m.art is None:
            png(f"{at}/AppIcon-dark.png", lambda: tile(m, 1024, share, None, tint=night), True)
            png(f"{at}/AppIcon-tinted.png", lambda: tile(mono, 1024, share, [(0.0, 0.0, 0.0, 1.0)], gray=True), False)
            rows += [{"appearances": [{"appearance": "luminosity", "value": v}], "filename": f"AppIcon-{v}.png", "idiom": "universal", "platform": "ios", "size": "1024x1024"} for v in ("dark", "tinted")]
        text(f"{at}/Contents.json", json.dumps({"images": rows, "info": {"author": "xcode", "version": 1}}, indent=2))
    if "android" in want:
        res = "android/res"
        for d, k in DENSITIES.items():
            png(f"{res}/mipmap-{d}/ic_launcher.png", lambda k=k: shaped(tile(m if k > 1 else small, round(48 * k), share, grounds), "round"), True)
            png(f"{res}/mipmap-{d}/ic_launcher_round.png", lambda k=k: shaped(tile(m if k > 1 else small, round(48 * k), min(share, 0.9 / (2 * m.radius)), grounds), "circle"), True)
            if m.art is None:
                png(f"{res}/mipmap-{d}/ic_launcher_foreground.png", lambda k=k: layer(m, round(108 * k)), True)
                png(f"{res}/mipmap-{d}/ic_launcher_monochrome.png", lambda k=k: layer(mono, round(108 * k), mono=True), True)
            else:
                png(f"{res}/mipmap-{d}/ic_launcher_background.png", lambda k=k: _spread(m, round(108 * k)), False)
            if m.art is None and len(grounds) > 1:
                png(f"{res}/mipmap-{d}/ic_launcher_background.png", lambda k=k: _plain(round(108 * k), grounds), False)
        image = m.art is not None or len(grounds) > 1
        back = "@mipmap/ic_launcher_background" if image else "@color/ic_launcher_background"
        front = '    <foreground android:drawable="@mipmap/ic_launcher_foreground" />\n    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />\n' if m.art is None else '    <foreground android:drawable="@android:color/transparent" />\n'
        xml = f'<?xml version="1.0" encoding="utf-8"?>\n<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">\n    <background android:drawable="{back}" />\n{front}</adaptive-icon>\n'
        text(f"{res}/mipmap-anydpi-v26/ic_launcher.xml", xml)
        text(f"{res}/mipmap-anydpi-v26/ic_launcher_round.xml", xml)
        if not image:
            text(f"{res}/values/ic_launcher_background.xml", f'<?xml version="1.0" encoding="utf-8"?>\n<resources>\n    <color name="ic_launcher_background">{to_hex(grounds[0])}</color>\n</resources>\n')
    if "play" in want:
        png("play/icon-512.png", lambda: tile(m, 512, share, grounds), True)
    tab = lambda q, px: tile(q, px, min(0.80, 0.90 / (2 * q.radius)) * min(1.0, scale), grounds)  # noqa: E731
    fav = lambda px: tab(small if px <= 48 else m, px)  # noqa: E731
    web_mask = min(0.60, 0.985 * SAFE_WEB / m.radius) * scale
    if "web" in want:
        files["web/favicon.ico"] = lambda f: _ico([shaped(fav(q), "round") for q in (16, 32, 48)], f)
        if m.vector:
            text("web/favicon.svg", _svg_tile(m, grounds, min(0.80, 0.90 / (2 * m.radius)) * min(1.0, scale)))
        else:
            notes.append("no favicon.svg: that needs the mark as SVG; favicon.ico and the PNGs cover every browser")
        png("web/apple-touch-icon.png", lambda: tile(m, 180, share, grounds), False)
        for q in (192, 512):
            png(f"web/icon-{q}.png", lambda q=q: shaped(tile(m, q, share, grounds), "round"), True)
            png(f"web/icon-maskable-{q}.png", lambda q=q: tile(m, q, web_mask, grounds), False)
        name = str(options.get("name") or mark.stem)
        icons = [{"src": f"/icon-{q}.png", "sizes": f"{q}x{q}", "type": "image/png", "purpose": "any"} for q in (192, 512)] + [{"src": f"/icon-maskable-{q}.png", "sizes": f"{q}x{q}", "type": "image/png", "purpose": "maskable"} for q in (192, 512)]
        text("web/site.webmanifest", json.dumps({"name": name, "short_name": name[:12], "icons": icons, "theme_color": to_hex(grounds[0]), "background_color": to_hex(grounds[0]), "display": "standalone"}, indent=2, ensure_ascii=False))
        text("web/head.html", '<link rel="icon" href="/favicon.ico" sizes="32x32">\n' + ('<link rel="icon" href="/favicon.svg" type="image/svg+xml">\n' if m.vector else "") + '<link rel="apple-touch-icon" href="/apple-touch-icon.png">\n<link rel="manifest" href="/site.webmanifest">\n')
    if "splash" in want and m.art is None:
        at = "ios/Splash.imageset"
        rows = []
        for look, g in (("", grounds), ("-dark", [dark])):
            once: dict[str, np.ndarray] = {}  # the three scales of a splash screen are one picture

            def screen(g: list[RGBA] = g, look: str = look, once: dict[str, np.ndarray] = once) -> np.ndarray:
                return once.setdefault("a", once["a"] if once else tile(m, 2732, 0.17 * scale, g, tint=night if look else None))

            for i, k in enumerate(("1x", "2x", "3x")):
                f = f"splash{look}-2732x2732{'' if i == 0 else f'-{i}'}.png"
                png(f"{at}/{f}", screen, False)
                rows.append({**({"appearances": [{"appearance": "luminosity", "value": "dark"}]} if look else {}), "filename": f, "idiom": "universal", "scale": k})
        text(f"{at}/Contents.json", json.dumps({"images": rows, "info": {"author": "xcode", "version": 1}}, indent=2))
        for d, k in DENSITIES.items():  # Android 12 and later: 288 dp, the mark inside the middle 192 dp
            png(f"android/res/drawable-{d}/splash_icon.png", lambda k=k: tile(m, round(288 * k), min(0.5, 0.985 * 192 / 288 / (2 * m.radius)), None), True)
        png("splash-icon.png", lambda: tile(m, 1024, 0.66, None), True)

    show = folder / "preview.png"
    ledger = Ledger(folder)
    ledger.guard([*(folder / rel for rel in files), show], bool(options.get("replace")))

    def put_down(f: Path, write: Callable[[Path], None], group: str) -> None:
        tmp = f.with_name(f".{f.name}")
        try:
            write(tmp)
            tmp.replace(f)
        finally:
            tmp.unlink(missing_ok=True)
        ledger.wrote(f, group)

    try:
        for rel, write in files.items():
            put_down(folder / rel, write, rel.split("/")[0])
    finally:
        ledger.keep()

    # ---- what a person would notice too late
    if m.art is None:
        lost = outside(layer(m, 432), SAFE_ANDROID)
        if lost > 0.002:
            warnings.append(f"{lost:.0%} of the mark leaves the safe zone of Android (66 of 108 dp) and is cut off by round launchers; scale {scale * 0.98 * SAFE_ANDROID / max(1e-6, _reach(layer(m, 432))):.2f} or less keeps it inside")
        lost = outside(tile(m, 512, web_mask, None), SAFE_WEB)
        if "web" in want and lost > 0.002:
            warnings.append(f"{lost:.0%} of the mark leaves the safe zone of maskable web icons (a circle of 80 %)")
        c = min(contrast(m.color, g) for g in grounds)
        if c < 1.8 and m.tones < 0.15:
            warnings.append(f"the mark hardly stands out from its background (contrast {c:.1f} to 1, 3 is good): choose another background")
    clear = readable(lambda px: tab(small, px))
    if clear < READS:
        warnings.append(f"the mark is not readable at 16 px (the size of a browser tab): {clear:.0%} of its drawing survives, {READS:.0%} and more is good. Give a simpler version for small sizes with options.small: one letter or shape, no fine lines, no words")
    pic = preview(m, mono, grounds, dark, share, adaptive, fav, night, warnings)
    pic[..., 3] = 255
    put_down(show, lambda f: _png(pic, f, False), "preview")
    gone, _ = ledger.finish()
    put = {"ios": "ios/*.appiconset and ios/*.imageset -> the Assets.xcassets of the app", "android": "android/res/* -> app/src/main/res", "play": "play/icon-512.png -> Play Console, or metadata/android/<language>/images/icon.png for fastlane", "web": "web/* -> the public root of the site; head.html holds the lines for <head>"}
    if "splash" in want and "android" in want and m.art is None:
        put["splash"] = f"Android 12: windowSplashScreenAnimatedIcon=@drawable/splash_icon and windowSplashScreenBackground={to_hex(grounds[0])}; Expo: splash-icon.png with backgroundColor"
    return {
        "folder": str(folder), "files": len(files), "background": ", ".join(to_hex(g) for g in grounds), "readable_at_16px": f"{clear:.0%}", **({"warnings": warnings} if warnings else {}), **({"notes": notes} if notes else {}),
        "put_them": {k: v for k, v in put.items() if k in want}, **({"removed_older_files": gone} if gone else {}), "preview": str(show),
    }  # fmt: skip


READS = 0.89  # single letters and shapes keep 95 % and more, a word about 87 %, thin lines under 80 %


def _reach(layer: np.ndarray) -> float:
    """How far the ink goes from the middle, times the side."""
    n = layer.shape[0]
    ys, xs = np.nonzero(layer[..., 3] > 24)
    return float(np.hypot(xs - n / 2 + 0.5, ys - n / 2 + 0.5).max() / n) if len(xs) else 0.0


def _ground(m: Mark, given: Any, brand: Any) -> list[RGBA]:
    if given:
        return [parse_color(g) for g in (given if isinstance(given, (list, tuple)) else [given])][:2]
    if m.ground:
        return [m.ground]
    if luminance(m.color) < 0.55:
        return [WHITE]
    names = [q for q in (brand.values() if isinstance(brand, dict) else [brand] if isinstance(brand, str) else brand or []) if isinstance(q, str)]
    own = next((parse_color(q) for q in names if contrast(parse_color(q), m.color) >= 3), None)
    return [own or parse_color("#16181D")]


def _for_dark(m: Mark) -> RGBA | None:
    """A dark mark in one colour is drawn lighter where the background is dark; None = leave the mark as it is."""
    if m.art is None and m.tones < 0.09 and contrast(m.color, parse_color("#141414")) < 3:
        return shade(m.color, 0.80) if oklch(m.color)[1] > 0.04 else WHITE
    return None


def _plain(px: int, colors: list[RGBA]) -> np.ndarray:
    r = Raster(px, px)
    dr.fill(r.canvas, px, px, colors)
    return r.done()


def _spread(m: Mark, px: int) -> np.ndarray:
    """A full picture as Android's background layer: whole within what launchers show, its blurred edge beyond."""
    inner = round(px * SEEN * 1.06)
    a = tile(m, inner, 1, None)
    out = cv2.GaussianBlur(cv2.resize(a, (px, px)), (0, 0), px * 0.03)
    o = (px - inner) // 2
    out[o : o + inner, o : o + inner] = a
    return out


def _ico(pics: list[np.ndarray], f: Path) -> None:
    from PIL import Image

    f.parent.mkdir(parents=True, exist_ok=True)
    ims = [Image.fromarray(_straight(p), "RGBA") for p in pics]
    ims[-1].save(f, format="ICO", sizes=[i.size for i in ims], append_images=ims[:-1])


def _svg_tile(m: Mark, grounds: list[RGBA], share: float) -> str:
    """The original drawing, untouched, on its rounded background."""
    from ..render.shapes import svg_size

    assert m.vector
    raw = m.vector.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"^\s*(<\?xml.*?\?>|<!DOCTYPE.*?>|<!--.*?-->|\s)*", "", raw, flags=re.DOTALL)
    nw, nh = svg_size(m.vector)
    head = re.match(r"<svg\b[^>]*>", raw, re.DOTALL)
    if not head:
        raise UserError(f"{m.vector.name} is not an SVG drawing")
    tag = head.group(0)
    box = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', tag)
    view = box.group(1) if box else f"0 0 {nw} {nh}"
    x0, y0, x1, y1 = m.box
    k = share * 512 / max((x1 - x0) * nw, (y1 - y0) * nh)
    w, h = nw * k, nh * k
    x, y = 256 - (x0 + m.centre[0] * (x1 - x0)) * w, 256 - (y0 + m.centre[1] * (y1 - y0)) * h
    extra = " ".join(q for q in re.findall(r'(?:xmlns:\w+|fill|stroke|stroke-width|stroke-linecap|stroke-linejoin|fill-rule|color|style)\s*=\s*"[^"]*"', tag))
    inner = raw[head.end() : raw.rfind("</svg>")]
    grad = "" if len(grounds) < 2 else f'<defs><linearGradient id="fw-ground" x1="0" y1="0" x2="0" y2="1"><stop stop-color="{to_hex(grounds[0])}"/><stop offset="1" stop-color="{to_hex(grounds[1])}"/></linearGradient></defs>'
    fill = to_hex(grounds[0]) if len(grounds) < 2 else "url(#fw-ground)"
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">{grad}<rect width="512" height="512" rx="112" fill="{fill}"/><svg x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" viewBox="{view}" {extra}>{inner}</svg></svg>\n'


# --------------------------------------------------------------------------- preview


def preview(m: Mark, mono: Mark, grounds: list[RGBA], dark: RGBA, share: float, adaptive: float, fav: Callable[[int], np.ndarray], night: RGBA | None, warnings: list[str]) -> np.ndarray:
    """Every shape and the small sizes on one picture."""
    W, pad = 1500, 40
    r = Raster(W, 1420 + 44 * len(warnings))
    cv = r.canvas
    cv.clear(skia.Color4f(0.945, 0.95, 0.96, 1))
    head, label = Style("Inter", 700, "left", 1.0, 0), Style("Inter", 500, "left", 1.0, 0)

    def put(a: np.ndarray, x: float, y: float, name: str = "", shadow: bool = False) -> None:
        im = skia.Image.fromarray(np.ascontiguousarray(a), skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
        if shadow:
            p = paint(WHITE)
            p.setImageFilter(skia.ImageFilters.DropShadow(0, 4, 9, 9, skia.Color(0, 0, 0, 60)))
            cv.drawImage(im, x, y, dr.SMOOTH, p)
        else:
            cv.drawImage(im, x, y)
        if name:
            block(name, label, 19, 230, lines=1, color=(0.32, 0.34, 0.38, 1)).draw(cv, x, y + a.shape[0] + 12)

    title = lambda s, y: block(s, head, 25, 1200, lines=1, color=INK).draw(cv, pad, y)  # noqa: E731
    y = 34.0
    title("iPhone and iPad", y)
    n = 200
    put(shaped(tile(m, n, share, grounds), "squircle"), pad, y + 46, "light", True)
    if m.art is None:
        up = [parse_color("#313131"), parse_color("#141414")]
        put(shaped(tile(m, n, share, up, tint=night), "squircle"), pad + 240, y + 46, "dark", True)
        g = tile(mono, n, share, [(0.0, 0.0, 0.0, 1.0)], gray=True).astype(np.float32)
        tone = np.array([0.42, 0.78, 1.0], np.float32)
        t = g.copy()
        t[..., :3] = g[..., :3] * tone + 26 * tone * (1 - g[..., :3] / 255)
        put(shaped(t.clip(0, 255).astype(np.uint8), "squircle"), pad + 480, y + 46, "tinted", True)
        for i, (g0, name) in enumerate(((grounds, "splash screen"), ([dark], "splash, dark"))):
            s = tile(m, 430, 0.30, g0, tint=night if i else None)[:, 115:315]
            put(s, 1030 + i * 230, y + 46)
            block(name, label, 19, 230, lines=1, color=(0.32, 0.34, 0.38, 1)).draw(cv, 1030 + i * 230, y + 488)
    y += 330
    title("Android, as launchers cut it", y)
    big = 300  # a layer of 108 dp; people see the middle 72
    full = tile(m, big, adaptive * SEEN, grounds) if m.art is None else _spread(m, big)
    o = (big - 200) // 2
    seen = full[o : o + 200, o : o + 200].copy()
    for i, sh in enumerate(("circle", "squircle", "round", "teardrop")):
        put(shaped(seen, sh), pad + i * 240, y + 46, {"round": "rounded square"}.get(sh, sh), True)
    y += 330
    title("Android layers", y)
    put(full, pad, y + 46, "both layers, 108 dp")
    c = (pad + big / 2, y + 46 + big / 2)
    cv.drawCircle(*c, SAFE_ANDROID * big, paint(parse_color("#FF2D55"), stroke=2))
    cv.drawRect(skia.Rect.MakeXYWH(c[0] - 100, c[1] - 100, 200, 200), paint(parse_color("#0A84FF"), stroke=1.5))
    block("red: safe zone   blue: what is shown", label, 17, 330, lines=1, color=(0.45, 0.47, 0.5, 1)).draw(cv, pad, y + 46 + big + 40)
    if m.art is None:
        for i, (g0, ink, name) in enumerate((("#D7E3FF", "#173B7A", "themed, light"), ("#1F2A44", "#C3D5FF", "themed, dark"))):
            q = tile(mono, big, adaptive * SEEN, None, mono=True).astype(np.float32) / 255
            base = np.ones((big, big, 4), np.float32)
            base[..., :3] = parse_color(g0)[:3]
            col = np.array(parse_color(ink)[:3], np.float32)
            base[..., :3] = base[..., :3] * (1 - q[..., 3:]) + col * q[..., 3:]
            put(shaped((base * 255).astype(np.uint8)[o : o + 200, o : o + 200], "circle"), pad + 370 + i * 240, y + 46, name, True)
    y += 440
    title("Small sizes, on light and on dark", y)
    x = float(pad)
    for ground, wide in ((WHITE, 440), (parse_color("#26282D"), 440)):
        cv.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y + 46, wide, 110), 14, 14), paint(ground))
        at = x + 24
        for px in (16, 24, 32, 48, 64, 96):
            a = shaped(fav(px), "round")
            put(a, round(at), round(y + 46 + 55 - px / 2))
            at += px + 26
        x += wide + 24
    z = shaped(fav(16), "round").repeat(10, 0).repeat(10, 1)
    put(z, x + 20, y + 20, "16 px, enlarged")
    z = shaped(fav(32), "round").repeat(5, 0).repeat(5, 1)
    put(z, x + 210, y + 20, "32 px, enlarged")
    y += 200
    for q in warnings:
        block("! " + q, label, 19, W - 2 * pad, lines=2, color=parse_color("#B00020")).draw(cv, pad, y)
        y += 46
    return r.done()
