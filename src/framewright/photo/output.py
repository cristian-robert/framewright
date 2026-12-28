"""File format, size, metadata, and exports for many places at once. Also paper: scans, passports, old prints."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..media import icc as colour
from . import see
from .base import Pic, gauss, luma, oklab, over, scale_to, smooth, unoklab
from ..core import places
from .files import FORMATS, gps, where
from .geometry import crisp, crop_window
from .schema import E, N, T, step


@step("convert", "output", "File format, quality and colour space", {
    "format": E(None, list(FORMATS)), "quality": T("int", None, 1, 100), "max_kb": N(None, 1, 1e6, "largest file size; quality, then size, are lowered to fit"), "bits": E(None, ["8", "16"], "16 for .png and .tif"),
    "background": T("color", desc="behind transparency when the format has none"), "lossless": T("bool", False),
    "color_space": E(None, ["srgb", "p3", "adobe_rgb", "prophoto", "cmyk", "source"], "default srgb; source = what the photo has, so an iPhone photo keeps its P3 colours; prophoto is 16 bit; cmyk goes into .tif or .jpg"),
    "profile": T("str", desc="for cmyk: fogra39, swop, gracol, uncoated, generic, the name of an installed ICC profile, or a path"), "intent": E(None, list(colour.INTENTS), "for cmyk, default relative with black point compensation"),
}, alias={"max_size_kb": "max_kb", "type": "format", "colour_space": "color_space", "colorspace": "color_space", "space": "color_space", "icc": "profile"})  # fmt: skip
def convert(p: Pic, o: dict[str, Any]) -> str:
    ext = FORMATS[o["format"]] if o["format"] else None
    space = o["color_space"] or ("cmyk" if o["profile"] else None)
    if o["bits"] == "16" and ext and ext not in (".png", ".tif"):
        raise UserError("16 bits need format png or tiff")
    if space == "cmyk":
        colour.find(o["profile"])  # a wrong name is better found now than after the work
        if ext and ext not in (".jpg", ".tif"):
            raise UserError(f"CMYK goes into tiff or jpg, not {o['format']}")
    elif o["profile"] or o["intent"]:
        raise UserError("convert: profile and intent belong to color_space cmyk")
    if space == "prophoto" and (o["bits"] == "8" or ext and ext not in (".png", ".tif")):
        raise UserError("ProPhoto needs 16 bits and format tiff or png", "Its steps are so wide that 8 bits show bands; for 8 bits use p3 or adobe_rgb")
    for k, n in (("format", "format"), ("quality", "quality"), ("max_kb", "max_kb"), ("background", "matte"), ("lossless", "lossless"), ("profile", "profile"), ("intent", "intent")):
        if o[k]:
            p.out[n] = o[k]
    if space:
        p.out["space"] = o["color_space"] = space
    if o["bits"] or space == "prophoto":
        p.out["bits"] = int(o["bits"] or 16)
    return "saved as " + ", ".join(f"{k} {v}" for k, v in o.items() if v)


@step("soft_proof", "output", "Look at the photo the way a print or another colour space will show it, and mark what does not fit. For looking (view_only), not for the final file", {
    "space": T("str", "cmyk", desc="srgb, p3, adobe_rgb, prophoto, cmyk, or an ICC profile as in convert"), "intent": E("relative", list(colour.INTENTS)), "mark": T("bool", True, desc="paint colours that do not fit"), "mark_color": T("color", "#FF00FF"),
    "paper": T("bool", False, desc="also the tint of the paper and the grey of its black"),
}, alias={"color_space": "space", "profile": "space", "gamut_warning": "mark"})  # fmt: skip
def soft_proof(p: Pic, o: dict[str, Any]) -> str:
    a = p.a
    s = o["space"].strip().lower().replace(" ", "_").replace("-", "_")
    if s in colour.SPACES and s != "rec2020":
        name = colour.SPACES[s].name
        rgb, bad = colour.to_file(a[..., :3], p.space, s)
        m = colour.matrix_profile(colour.profile(s))
        assert m is not None
        out = colour.decode(rgb, m, p.space) if s != "srgb" else colour.convert(rgb, "srgb", p.space)
        far = ""
    else:
        icc, name = colour.find(None if s == "cmyk" else o["space"], None)
        out, d = colour.proof(a, p.space, icc, o["intent"], o["paper"])
        bad = (d > colour.VISIBLE * 1.25) & (a[..., :3].max(-1) > 0.08)  # near black the numbers move without anyone seeing it
        far = f"; they move by {float(d[bad].mean()) * 100:.0f} on average, where 2 is just visible" if bad.any() else ""
    share = float(bad.mean())
    names = where(p.shown(a), bad) if share else ""
    if o["mark"] and share:
        out = np.where(bad[..., None], p.ink(o["mark_color"])[:3], out)
    p.tone(np.asarray(out, np.float32))
    p.out["proof"] = True
    return f"{share * 100:.1f}% of the picture lies outside {name}" + (f", mostly {names}{far}" if share else "") + (". The marked places will lose colour strength" if share > 0.002 else ". Nothing to worry about")


@step("strip_metadata", "output", "Remove camera data, location and every other tag")
def strip_metadata(p: Pic, o: dict[str, Any]) -> str:
    p.out["strip"] = True
    return "metadata removed" + (" (it had a GPS position)" if gps(p) else "" if p.meta else " (there was none)")


@step("metadata", "output", "Write title, caption, creator, copyright, keywords and rating as EXIF, IPTC and XMP. As the only step it copies the picture of a JPEG, PNG, WebP or TIFF without saving it again", {
    "title": T("str"), "caption": T("str"), "creator": T("any", desc="a name or a list of names"), "copyright": T("str"), "keywords": T("any", desc="a list, replaces what is there"), "add_keywords": T("any"), "rating": T("int", None, 0, 5),
    "existing": E("keep", ["keep", "no_location", "strip"], "what the photo already says"),
}, alias={"description": "caption", "author": "creator", "artist": "creator", "tags": "keywords", "stars": "rating"})  # fmt: skip
def metadata_(p: Pic, o: dict[str, Any]) -> str:
    from . import metadata

    had = metadata.summary(p.meta) if p.meta is not None else {}
    new: dict[str, Any] = {k: o[k].replace("{name}", p.path.stem) if isinstance(o[k], str) else o[k] for k in ("title", "caption", "copyright", "rating") if o[k] is not None}
    for k in ("creator", "keywords", "add_keywords"):
        v = o[k]
        if v is None:
            continue
        if isinstance(v, str):
            v = [x.strip() for x in (v.split(",") if k != "creator" else [v])]
        if not isinstance(v, (list, tuple)) or not all(isinstance(x, (str, int, float)) for x in v):
            raise UserError(f"metadata.{k}: expected a list of words, got {o[k]!r}")
        v = list(dict.fromkeys(str(x) for x in v if str(x).strip()))
        new["keywords" if k == "add_keywords" else k] = v if k != "add_keywords" else list(dict.fromkeys([*(new.get("keywords") or had.get("keywords") or []), *v]))
    p.out["meta"] = {**(p.out.get("meta") or {}), **new}
    if o["existing"] == "strip":
        p.out["strip"] = True
    elif o["existing"] == "no_location":
        p.out["no_place"] = True
    if not new and o["existing"] == "keep":
        raise UserError("metadata needs something to write", "Fields: title, caption, creator, copyright, keywords, add_keywords, rating; existing: no_location or strip")
    said = [f"{k} {', '.join(v) if isinstance(v, list) else v!r}"[:120] for k, v in new.items()]
    said += {"keep": [], "no_location": ["location removed" if gps(p) else "there was no location"], "strip": ["everything else removed"]}[o["existing"]]
    return "; ".join(said)


@step("dpi", "output", "Print resolution written into the file; with width_mm or width_in also resizes", {"dpi": T("int", 300, 30, 4800), "width_mm": N(None, 1, 10000), "height_mm": N(None, 1, 10000, "exact height, when the shape already fits"), "width_in": N(None, 0.1, 400)}, alias={"value": "dpi"})  # fmt: skip
def dpi(p: Pic, o: dict[str, Any]) -> str:
    d = o["dpi"]
    p.out["dpi"] = d
    mm = o["width_mm"] or (o["width_in"] * 25.4 if o["width_in"] else None)
    was = p.w
    if mm:
        W = max(1, round(mm / 25.4 * d))
        p.a = scale_to(p.a, W, max(1, round(o["height_mm"] / 25.4 * d if o["height_mm"] else p.h * W / p.w)))
    s = f"{d} dpi: prints at {p.w / d * 2.54:.1f} x {p.h / d * 2.54:.1f} cm"
    return s + (f", enlarged {p.w / was:.1f}x, so fine detail will be soft" if p.w / was > 1.5 else "")


SOCIAL = ["instagram_portrait", "instagram_square", "instagram_story", "facebook_post", "x_post", "linkedin_post", "pinterest"]


@step("sizes", "output", "Write one file per platform or size, each cropped around the subject", {
    "platforms": T("any", SOCIAL, desc="places from catalog(kind='places'): instagram_grid, youtube_thumbnail, play_feature, steam_header, og_image..., shapes like 4k, or \"WIDTHxHEIGHT\""), "focus": T("any", "subject"), "fit": E("auto", ["auto", "crop", "pad"], "auto pads when a crop would cut the subject"), "background": T("any", "blur", desc="for padding"),
}, alias={"list": "platforms", "names": "platforms", "to": "platforms"})  # fmt: skip
def sizes(p: Pic, o: dict[str, Any]) -> str:
    from .compose import backdrop

    names = o["platforms"]
    names = SOCIAL if names in ("all", "social") else [names] if isinstance(names, str) else names
    if not isinstance(names, (list, tuple)) or not names:
        raise UserError("sizes.platforms: give a list of names", "Places from catalog(kind=\"places\"), or WIDTHxHEIGHT")
    said = []
    for n in names:
        q = places.named_size(str(n))
        to = places.find(str(n))
        if q is None:
            try:
                a, b = (int(v) for v in str(n).lower().replace("×", "x").split("x"))
                q = (a, b)
            except ValueError:
                places.place(str(n))  # says which names are close
                raise
            if not (8 <= a <= 16000 and 8 <= b <= 16000):
                raise UserError(f"sizes: {n} is out of range (8 to 16000 px a side)")
        W, H = q
        (x0, y0, x1, y1), _ = crop_window(p, W / H, o["focus"], None)
        if to and to.smallest and x1 - x0 < W:  # larger is better here, but not by enlarging
            W, H = max(to.smallest, (x1 - x0, round((x1 - x0) * H / W)))
        pad = o["fit"] == "pad"
        if o["fit"] == "auto":
            pad = _cuts(p, (x0, y0, x1, y1), o["focus"])
        if pad:
            f = min(W / p.w, H / p.h)
            s = scale_to(p.a, max(1, round(p.w * f)), max(1, round(p.h * f)))
            bg = backdrop(p, o["background"], W, H)
            y, x = (H - s.shape[0]) // 2, (W - s.shape[1]) // 2
            bg[y : y + s.shape[0], x : x + s.shape[1]] = over(bg[y : y + s.shape[0], x : x + s.shape[1]], s)
            out = bg
        else:
            t = Pic(p.eng, scale_to(p.a[y0:y1, x0:x1], W, H), p.path, space=p.space)
            if W < 0.6 * (x1 - x0):
                crisp(t, 0.22)
            out = t.a
        if to and to.alpha == "no" and out[..., 3].min() < 1:
            out = over(np.ones_like(out), out)
        p.extra.append((str(n).lower().replace(" ", "_"), out, {"max_kb": to.max_mb * 1000} if to and to.max_mb else {}))
        said.append(f"{n} {W}x{H}" + (" padded" if pad else f" enlarged {W / (x1 - x0):.1f}x" if W > (x1 - x0) * 1.3 else ""))
    p.out["only_extra"] = True
    return ", ".join(said)


def _cuts(p: Pic, win: tuple[int, int, int, int], focus: Any) -> bool:
    """Would this window lose an important part of the subject?"""
    x0, y0, x1, y1 = win
    fs, _ = see.faces(p)
    fs = [f for f in fs if f.size > 0.5 * fs[0].size] if fs else []
    for f in fs:
        g = f.size * 0.1
        if f.box[0] - g < x0 - 1 and x0 > 0 or f.box[1] - g < y0 - 1 and y0 > 0 or f.box[2] + g > x1 + 1 and x1 < p.w or f.box[3] + g > y1 + 1 and y1 < p.h:
            return True
    if fs:
        return False
    try:
        m, how = see.subject(p)
    except UserError:
        return False
    if "GrabCut" in how or m.mean() > 0.6:
        return False
    return float(m[y0:y1, x0:x1].sum()) < 0.72 * float(m.sum())


# --------------------------------------------------------------------------- paper


@step("clean_paper", "paper", "Even light and clean white for photographed paper or whiteboards", {"mode": E("color", ["color", "gray", "bw"]), "strength": N(0.85, 0, 1), "saturation": N(1.15, 0, 3), "contrast": N(0.5, 0, 1, "darkens the ink")})
def clean_paper(p: Pic, o: dict[str, Any]) -> str:
    a = np.clip(p.a[..., :3], 0, 1)
    f = min(1.0, 900 / max(p.w, p.h))
    s = cv2.resize(a, (max(8, round(p.w * f)), max(8, round(p.h * f))), interpolation=cv2.INTER_AREA)
    # light on the bare paper: bright percentile around each place, ink ignored
    z = max(9, int(max(s.shape[:2]) * 0.035) | 1)
    bg = np.dstack([cv2.morphologyEx(cv2.medianBlur((s[..., i] * 255).astype(np.uint8), 5), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (z, z))) for i in range(3)]).astype(np.float32) / 255
    y = luma(bg)
    # large dark areas (pictures, a dark desk) are not paper: do not turn them white
    floor = float(np.percentile(y, 75)) * 0.55
    bg = np.where(y[..., None] < floor, np.maximum(bg, np.median(bg[y >= floor], 0) * 0.8), bg)
    bg = gauss(bg, max(s.shape[:2]) * 0.03)
    before = float(np.ptp(np.percentile(luma(bg), [3, 97])))
    bg = cv2.resize(bg, (p.w, p.h), interpolation=cv2.INTER_CUBIC)
    flat = a / np.maximum(bg, 0.05) * 0.985
    y2 = luma(flat)
    n = y2.copy()
    paper = smooth(y2, 0.78, 0.94)
    n = n + (1 - n) * paper * o["strength"]
    ink = (1 - smooth(y2, 0.25, 0.8)) * o["contrast"]
    n = n * (1 - ink * 0.45)
    if o["mode"] == "color":
        lab = oklab(np.clip(flat * (n / np.maximum(y2, 0.02))[..., None], 0, 1.05))
        c = np.hypot(lab[..., 1], lab[..., 2])
        lab[..., 1:] *= (smooth(c, 0.008, 0.03) * o["saturation"])[..., None]
        out = unoklab(lab)
    else:
        if o["mode"] == "bw":
            n = smooth(n, 0.45, 0.80)
        out = np.repeat(n[..., None], 3, 2)
    p.tone(np.clip(out, 0, 1).astype(np.float32))
    return f"paper evened out (brightness across the sheet varied by {before * 100:.0f}%), {o['mode']}"


@step("dust", "paper", "Remove scratches and dust from a scanned print", {"sensitivity": N(0.5, 0, 1), "size": N(0.011, 0.0005, 0.05, "widest defect, share of the short side")})
def dust(p: Pic, o: dict[str, Any]) -> str:
    rgb = np.clip(p.a[..., :3], 0, 1)
    y = luma(rgb).astype(np.float32)
    n = max(3, int(o["size"] * min(p.w, p.h)) | 1)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    top, bot = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, el), cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, el)
    # How bright and dark the neighbourhood normally gets, without the few defect pixels in it.
    f = min(1.0, 700 / max(p.w, p.h))
    s = (cv2.resize(cv2.medianBlur((y * 255).astype(np.uint8), 3), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)).astype(np.float32) / 255
    mean = cv2.GaussianBlur(s, (0, 0), 14)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(s * s, (0, 0), 14) - mean**2, 0))
    up = lambda x: cv2.resize(x, (p.w, p.h), interpolation=cv2.INTER_LINEAR)
    mean, sd = up(mean), up(sd)
    lab = oklab(rgb)
    pale = 1 - smooth(np.hypot(lab[..., 1], lab[..., 2]), 0.03, 0.075)  # dust and scratches have no colour of their own
    z = 3.1 - 2.0 * o["sensitivity"]
    t = 0.12 - 0.09 * o["sensitivity"]
    m = (((top > t) & (y > mean + z * sd * 0.8) & (pale > 0.4)) | ((bot > t * 1.6) & (y < mean - z * sd * 1.2) & (pale > 0.4))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnt, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    found = 0
    for i in range(1, cnt):
        w, h, area = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        long = max(w, h)
        if area < 2 or (long > n * 2.5 and area / long > n):
            continue
        keep[lb == i] = 1 if cnt < 4000 else 0
        found += 1
    if cnt >= 4000:
        return "too many small details look like dust here, nothing changed (lower the sensitivity)"
    share = float(keep.mean())
    if not found:
        return "no dust or scratches found"
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    u = (np.clip(p.a[..., 2::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    fill = cv2.inpaint(u, keep, max(2, n // 2), cv2.INPAINT_TELEA)[..., ::-1].astype(np.float32) / 255
    k = np.clip(cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.8) * 1.4, 0, 1)[..., None]
    p.tone(p.a[..., :3] * (1 - k) + fill * k)
    return f"{found} spots and scratches filled ({share * 100:.2f}% of the picture)"


PASSPORT = {  # width mm, height mm, head height (chin to crown) mm, space above the head mm
    "eu": (35, 45, 33.5, 4.0), "uk": (35, 45, 31.5, 5.0), "us": (50.8, 50.8, 30.5, 6.5), "ca": (50, 70, 33.5, 10.0), "in": (50.8, 50.8, 30.5, 6.5), "cn": (33, 48, 30.5, 4.0), "jp": (35, 45, 33.5, 4.0), "au": (35, 45, 33.5, 4.0), "br": (50, 70, 34.0, 9.0),
}  # fmt: skip


@step("passport", "paper", "ID photo: plain background, head at the official size, upright", {"country": E("eu", list(PASSPORT)), "size_mm": T("any", desc="[width, height] instead of a country"), "head_mm": N(None, 5, 200), "dpi": T("int", 600, 150, 1200), "background": T("color", "#FFFFFF"), "sheet": T("bool", False, desc="a 10x15 cm sheet with several copies")})  # fmt: skip
def passport(p: Pic, o: dict[str, Any]) -> str:
    fs, how = see.faces(p, need=True)
    f = fs[0]
    if len(fs) > 1 and fs[1].size > 0.5 * f.size:
        raise UserError(f"An ID photo shows one person and there are {len(fs)} faces here", "Crop to one person first")
    w_mm, h_mm, head, above = PASSPORT[o["country"]]
    if o["size_mm"]:
        try:
            w_mm, h_mm = (float(v) for v in (o["size_mm"].lower().split("x") if isinstance(o["size_mm"], str) else o["size_mm"]))
        except (TypeError, ValueError):
            raise UserError(f"passport.size_mm: expected [35, 45], got {o['size_mm']!r}") from None
        head, above = h_mm * 0.74, h_mm * 0.09
    head = o["head_mm"] or head
    said = []
    m, mhow = see.subject(p, "best", "person")
    m = m * p.a[..., 3]
    topless = bool((m[:2, int(max(0, f.box[0])) : int(f.box[2])] > 0.5).mean() > 0.15)
    if len(f.eyes) == 2:
        (ax, ay), (bx, by) = f.eyes
        roll = math.degrees(math.atan2(by - ay, bx - ax))
        if 0.5 < abs(roll) < 20:
            from .geometry import turn

            side = Pic(p.eng, np.dstack([np.repeat(m[..., None], 3, 2), np.ones_like(m)]).astype(np.float32), p.path)
            turn(side, -roll, expand=True)
            m = np.clip(side.a[..., 0] * side.a[..., 3], 0, 1)
            turn(p, -roll, expand=True)
            said.append(f"head levelled by {-roll:+.1f}°")
            fs, how = see.faces(p, need=True)
            f = fs[0]
    from .retouch import clean_edges

    x0, x1 = int(max(0, f.box[0])), int(min(p.w, f.box[2]))
    col = m[: int(f.box[3]), x0:x1].max(1) > 0.5
    crown = float(np.argmax(col)) if col.any() else f.box[1] - f.size * 0.3
    pts = [q for n, v in f.parts.items() if "contour" in n or "jaw" in n or n == "face" for q in v]
    chin = max((q[1] for q in pts), default=f.box[3])
    px_mm = (chin - crown) / head
    W = w_mm * px_mm
    cx = (f.eyes[0][0] + f.eyes[1][0]) / 2 if len(f.eyes) == 2 else f.center[0]
    head_rows = m[max(0, int(crown)) : max(1, int(chin)), int(max(0, f.box[0] - f.size)) : int(f.box[2] + f.size)].max(0) > 0.5
    if head_rows.any():  # between the eyes and the middle of the whole head, which are the same when it faces the camera
        xs = np.nonzero(head_rows)[0] + int(max(0, f.box[0] - f.size))
        cx = (cx + (xs[0] + xs[-1]) / 2) / 2
    top = crown - above * px_mm
    fg = np.dstack([clean_edges(p.a[..., :3], m), m]).astype(np.float32)
    out_w, out_h = round(w_mm / 25.4 * o["dpi"]), round(h_mm / 25.4 * o["dpi"])
    s = out_w / W
    M = np.array([[s, 0, -(cx - W / 2) * s], [0, s, -top * s], [0, 0, 1.0]])
    if s < 0.8:  # shrink cleanly first
        fg = scale_to(fg, round(p.w * s), round(p.h * s))
        M = np.array([[1, 0, -(cx - W / 2) * s], [0, 1, -top * s], [0, 0, 1.0]])
    from .base import warp

    lay = warp(fg, M, out_w, out_h)
    al = lay[..., 3]
    hy0, hy1 = round((crown - top) * s), round((chin - top) * s)
    faults = []
    if topless:
        faults.append("the top of the head is cut off in the photo")
    if al[-2:, round(out_w * 0.35) : round(out_w * 0.65)].min(initial=1) < 0.5:
        faults.append("the photo ends above the lower edge")
    if max(al[hy0:hy1, :2].max(initial=0), al[hy0:hy1, -2:].max(initial=0)) > 0.5:
        faults.append("the head touches the side of the frame")
    if abs(f.yaw) > 0.2:
        faults.append(f"the head is turned by {abs(math.degrees(f.yaw)):.0f}°")
    c4 = np.array([*p.ink(o["background"])[:3], 1.0], np.float32)
    p.a = over(np.full((out_h, out_w, 4), c4, np.float32), lay)
    p.out["dpi"] = o["dpi"]
    said.insert(0, f"{w_mm:g}x{h_mm:g} mm at {o['dpi']} dpi, head {head:g} mm (from {how}, {mhow})")
    if s > 1.35:
        said.append(f"the source is small: enlarged {s:.1f}x")
    if faults:
        said.append(f"warning: {', '.join(faults)}, so an authority would refuse it; use a frontal photo with room around the head and shoulders")
    if o["sheet"]:
        d = o["dpi"]
        SW, SH = round(152 / 25.4 * d), round(102 / 25.4 * d)
        g = round(2 / 25.4 * d)
        best = max(((SW + g) // (p.w + g), (SH + g) // (p.h + g), SW, SH), ((SH + g) // (p.w + g), (SW + g) // (p.h + g), SH, SW), key=lambda q: q[0] * q[1])
        nx, ny, sw, sh = best
        if nx * ny:
            sheet = np.ones((sh, sw, 4), np.float32)
            ox, oy = (sw - nx * p.w - (nx - 1) * g) // 2, (sh - ny * p.h - (ny - 1) * g) // 2
            for j in range(ny):
                for i in range(nx):
                    y, x = oy + j * (p.h + g), ox + i * (p.w + g)
                    sheet[max(0, y - 1) : y + p.h + 1, max(0, x - 1) : x + p.w + 1, :3] = 0.8
                    sheet[y : y + p.h, x : x + p.w] = p.a
            p.a = sheet
            said.append(f"{nx * ny} copies on a 10x15 cm sheet")
    said.append("check the current rules of the authority; retouched faces are refused")
    return "; ".join(said)

