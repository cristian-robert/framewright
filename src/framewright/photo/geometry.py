"""Shape, size and perspective."""

from __future__ import annotations

import math
import re
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from . import see
from .base import Pic, gauss, luma, scale_to, warp
from .schema import E, N, T, step


def ratio(v: Any, p: Pic, where: str = "aspect") -> float:
    """width / height from "4:5", "4x5", 0.8 or "original"."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.02 < v < 50:
        return float(v)
    s = str(v).strip().lower()
    named = {"original": p.w / p.h, "square": 1.0, "portrait": 4 / 5, "landscape": 3 / 2, "story": 9 / 16, "wide": 16 / 9, "a4": 210 / 297, "a4_landscape": 297 / 210}
    if s in named:
        return named[s]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[:x/]\s*(\d+(?:\.\d+)?)", s)
    if m and float(m.group(1)) > 0 and float(m.group(2)) > 0:
        return float(m.group(1)) / float(m.group(2))
    raise UserError(f"{where}: {v!r} is not an aspect", 'Use "4:5", 1.5 or "original"')


# --------------------------------------------------------------------------- crop


def interest(p: Pic, focus: Any) -> tuple[tuple[float, float, float, float] | None, tuple[float, float], str]:
    """What a crop must keep: its box, the point to centre on, and what it is."""
    if isinstance(focus, (list, tuple)):
        x, y = p.points([focus], "focus")[0]
        return None, (float(x), float(y)), "the given point"
    if focus == "center":
        return None, (p.w / 2, p.h / 2), "the centre"
    if focus not in ("subject", "face", "auto"):
        raise UserError(f"crop.focus: {focus!r}", 'Use "subject", "face", "auto" (face if there is one), "center" or [x, y]')
    fs, _ = see.faces(p)
    fs = [f for f in fs if f.size > 0.35 * fs[0].size] if fs else []
    if focus == "auto":
        focus = "face" if fs else "subject"
    if focus == "face" and not fs:
        raise UserError("No face found to focus the crop on", 'Use focus "subject" or a point')
    box = None
    if focus != "face":
        try:
            m, how = see.subject(p)
            s = cv2.resize(m, (max(1, round(p.w * 400 / max(p.w, p.h))), max(1, round(p.h * 400 / max(p.w, p.h)))), interpolation=cv2.INTER_AREA)
            if 0.003 < s.mean() < 0.95 and "GrabCut" not in how:
                xs, ys = np.nonzero(s.max(0) > 0.5)[0], np.nonzero(s.max(1) > 0.5)[0]
                fx, fy = p.w / s.shape[1], p.h / s.shape[0]
                box = (xs[0] * fx, ys[0] * fy, (xs[-1] + 1) * fx, (ys[-1] + 1) * fy)
        except UserError:
            pass
    if fs:
        x0, y0, x1, y1 = min(f.box[0] for f in fs), min(f.box[1] for f in fs), max(f.box[2] for f in fs), max(f.box[3] for f in fs)
        z = fs[0].size
        fb = (x0 - z * 0.25, y0 - z * 0.45, x1 + z * 0.25, y1 + z * 0.35)
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        if focus == "face" or box is None:
            return fb, c, f"{len(fs)} face{'s' * (len(fs) != 1)}"
        return (min(box[0], fb[0]), min(box[1], fb[1]), max(box[2], fb[2]), max(box[3], fb[3])), ((box[0] + box[2]) / 2 * 0.4 + c[0] * 0.6, c[1]), "the subject and the face"
    if box is not None:
        return box, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), "the subject"
    try:
        x, y = see.ask(p, "saliency", {}, 1600).data["focus"]
        return None, (float(x) * p.w, float(y) * p.h), "the spot that draws the eye"
    except (UserError, KeyError, TypeError, ValueError):
        pass
    s = see.saliency(p.small(400)) ** 2
    yy, xx = np.mgrid[0 : s.shape[0], 0 : s.shape[1]]
    return None, (float((s * xx).sum() / s.sum() / s.shape[1] * p.w), float((s * yy).sum() / s.sum() / s.shape[0] * p.h)), "the area that stands out most"


def crop_window(p: Pic, r: float, focus: Any, margin: float | None) -> tuple[tuple[int, int, int, int], str]:
    """Best window of aspect r around the focus."""
    W, H = (p.w, p.w / r) if p.w / p.h < r else (p.h * r, p.h)
    box, (cx, cy), what = interest(p, focus)
    note = what
    if box and margin is not None:  # move in until the subject has this much air
        bw, bh = (box[2] - box[0]) * (1 + 2 * margin), (box[3] - box[1]) * (1 + 2 * margin)
        w = min(W, max(bw, bh * r))
        W, H = w, w / r
    x, y = cx - W / 2, cy - H / 2
    if what.endswith(("face", "faces")):
        y = cy - H * (0.42 if r > 0.9 else 0.38)  # eyes above the middle
    if box:
        if box[2] - box[0] <= W:
            x = min(max(x, box[2] - W), box[0])
        if box[3] - box[1] <= H:
            y = min(max(y, box[3] - H), box[1])
        elif not what.endswith(("face", "faces")):
            y = max(min(y, box[1]), box[1] - H * 0.06)  # too tall to fit: keep the top
    x, y = min(max(0.0, x), p.w - W), min(max(0.0, y), p.h - H)
    x0, y0 = round(x), round(y)
    w, h = min(p.w - x0, round(W)), min(p.h - y0, round(H))
    return (x0, y0, x0 + w, y0 + h), note


@step("crop", "geometry", "Cut to a shape, around what matters", {
    "aspect": T("any", desc='"4:5", 1.5, "original"'), "box": T("box"), "focus": T("any", "subject", desc='"subject", "face", "auto" (face if there is one), "center" or [x, y]'),
    "margin": N(None, 0, 3, "moves in until the focus has this much air, as a share of its size"),
}, alias={"ratio": "aspect", "padding": "margin"})  # fmt: skip
def crop(p: Pic, o: dict[str, Any]) -> str:
    was = f"{p.w}x{p.h}"
    if o["box"]:
        x0, y0, x1, y1 = p.box(o["box"], "crop.box")
        if o["aspect"]:
            r = ratio(o["aspect"], p, "crop.aspect")
            w, h = x1 - x0, y1 - y0
            nw, nh = (w, w / r) if w / h < r else (h * r, h)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            x0, y0, x1, y1 = round(cx - nw / 2), round(cy - nh / 2), round(cx + nw / 2), round(cy + nh / 2)
        what = "the given box"
    elif o["aspect"] or o["margin"] is not None:
        (x0, y0, x1, y1), what = crop_window(p, ratio(o["aspect"] or "original", p, "crop.aspect"), o["focus"], o["margin"])
    else:
        raise UserError("crop needs 'aspect', 'box' or 'margin'", '{"do": "crop", "aspect": "4:5", "focus": "subject"}')
    p.a = p.a[y0:y1, x0:x1].copy()
    return f"cropped {was} to {p.w}x{p.h} at x {x0}, y {y0}, around {what}"


# --------------------------------------------------------------------------- straightening


def segments(g: np.ndarray) -> np.ndarray:
    """Line segments [x0, y0, x1, y1] of a gray float picture, longest first."""
    u = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    try:
        s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(u)[0]
    except cv2.error:
        s = cv2.HoughLinesP(cv2.Canny(u, 60, 160), 1, np.pi / 720, 60, minLineLength=min(u.shape) // 10, maxLineGap=4)
    if s is None:
        return np.zeros((0, 4))
    s = s.reshape(-1, 4).astype(np.float64)
    n = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    keep = n > min(u.shape) * 0.045
    return s[keep][np.argsort(-n[keep])]


def tilt(p: Pic, limit: float = 15.0) -> tuple[float, float, str]:
    """Clockwise degrees the picture leans, how sure that is (0..1), and from which lines."""
    g = luma(p.small(1200)).astype(np.float32)
    s = segments(cv2.GaussianBlur(g, (0, 0), 1.0))
    if len(s) < 3:
        return 0.0, 0.0, "no lines"
    dx, dy = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
    n = np.hypot(dx, dy) / min(g.shape)
    ang = np.degrees(np.arctan2(dy, dx)) % 180
    hor = np.where(ang > 90, ang - 180, ang)  # deviation from horizontal, clockwise is plus
    ver = ang - 90
    grid = np.arange(-limit, limit + 0.01, 0.05)

    def vote(dev: np.ndarray, w: np.ndarray) -> np.ndarray:
        q = np.abs(dev) <= limit + 1
        d = grid[:, None] - dev[q][None]
        return (np.exp(-(d**2) / (2 * 0.35**2)) * w[q][None]).sum(1)

    w = np.minimum(n, 1.2) ** 1.5
    # Verticals near the edges lean from perspective, so they count by how central they are.
    cx = ((s[:, 0] + s[:, 2]) / 2 / g.shape[1] - 0.5) * 2
    # Level lines may run away from the camera (railings, streets), so uprights count double.
    vh, vv = vote(hor, w), 2.0 * vote(ver, w * (1 - 0.75 * np.abs(cx)))
    prior = np.exp(-(grid**2) / (2 * 7.0**2))
    both = (vh + vv) * prior
    i = int(np.argmax(both))
    a = float(grid[i])
    near = np.abs(grid - a) < 0.8
    # sub-step peak
    a = float((grid[near] * both[near] ** 2).sum() / (both[near] ** 2).sum())
    rival = both[np.abs(grid - a) > 2.0]
    peak = float(both[i])
    sure = float(np.clip((peak / (float(rival.max()) + 0.05) - 1.0) / 0.8, 0, 1) * np.clip(peak / 0.35, 0, 1))
    return a, sure, "level lines" if vh[i] >= vv[i] else "upright lines"


def inner(w: float, h: float, deg: float, r: float | None = None) -> tuple[float, float]:
    """Largest upright rectangle of aspect r (default: the picture's) inside a w x h rectangle turned by deg."""
    r = r or w / h
    a = math.radians(abs(deg))
    c, s = abs(math.cos(a)), abs(math.sin(a))
    k = min(w / (r * c + s), h / (r * s + c))
    return r * k, k


def turn(p: Pic, deg: float, expand: bool = False, fill: Any = None) -> None:
    """Rotate clockwise around the centre; without expand the empty corners are cropped away."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if expand:
        W, H = round(p.w * abs(c) + p.h * abs(s)), round(p.w * abs(s) + p.h * abs(c))
    else:
        iw, ih = inner(p.w, p.h, deg)
        W, H = max(1, int(iw)), max(1, int(ih))
    m = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[1, 0, -p.w / 2], [0, 1, -p.h / 2], [0, 0, 1]])
    was = float(p.a[..., 3].min())
    p.a = warp(p.a, m, W, H, fill)
    if not expand and was > 0.999:
        p.a[..., 3] = 1


@step("straighten", "geometry", "Level the horizon or upright lines and crop the corners", {"angle": N(None, -45, 45, "clockwise degrees; empty = measure it"), "max": N(12, 0.5, 45, "largest tilt to look for")})
def straighten(p: Pic, o: dict[str, Any]) -> str:
    if o["angle"] is not None:
        turn(p, o["angle"])
        return f"rotated {o['angle']:+.1f}° and cropped to {p.w}x{p.h}"
    a, sure, what = tilt(p, o["max"])
    if sure < 0.12:
        return "no clear horizon or upright lines found, left as it was (pass 'angle' to set it)"
    if abs(a) < 0.12:
        return f"already level within {abs(a):.2f}°"
    turn(p, -a)
    return f"{what} leaned {abs(a):.1f}° {'clockwise' if a > 0 else 'anticlockwise'}, rotated back and cropped to {p.w}x{p.h}" + ("" if sure > 0.35 else " (weak evidence, please check)")


@step("rotate", "geometry", "Turn clockwise", {"angle": N(90, -360, 360), "expand": T("bool", True, desc="keep the whole picture; false crops to the inside"), "fill": T("color", desc="colour of the new corners, empty = transparent")}, alias={"degrees": "angle"})  # fmt: skip
def rotate(p: Pic, o: dict[str, Any]) -> str:
    d = o["angle"] % 360
    if abs(d / 90 - round(d / 90)) < 1e-6:
        p.a = np.ascontiguousarray(np.rot90(p.a, -round(d / 90) % 4))
    else:
        turn(p, d if d <= 180 else d - 360, o["expand"], p.ink(o["fill"]) if o["fill"] else None)
    return f"rotated {o['angle']:g}° to {p.w}x{p.h}"


@step("flip", "geometry", "Mirror", {"axis": E("horizontal", ["horizontal", "vertical", "both"])}, alias={"direction": "axis"})
def flip(p: Pic, o: dict[str, Any]) -> str:
    a = p.a
    if o["axis"] != "vertical":
        a = a[:, ::-1]
    if o["axis"] != "horizontal":
        a = a[::-1]
    p.a = np.ascontiguousarray(a)
    return f"mirrored {o['axis']}ly" if o["axis"] != "both" else "mirrored both ways"


# --------------------------------------------------------------------------- perspective


def quad(p: Pic) -> tuple[np.ndarray, float] | None:
    """Corners of a sheet of paper, screen or sign (TL TR BR BL, px) and how good the fit is."""
    s = p.small(800)
    h, w = s.shape[:2]
    lab = cv2.cvtColor((s * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    best: tuple[float, np.ndarray] | None = None
    maps = []
    for i in range(3):
        ch = cv2.bilateralFilter(lab[..., i], 9, 40, 9)
        t, _ = cv2.threshold(ch, 0, 255, cv2.THRESH_OTSU)
        maps.append((ch > t).astype(np.uint8) * 255)
        if i:
            maps.append((ch <= t).astype(np.uint8) * 255)
        hi = max(30.0, float(t))
        maps.append(cv2.dilate(cv2.Canny(ch, hi * 0.3, hi * 0.8), np.ones((3, 3), np.uint8)))
    grad = np.hypot(*(cv2.Sobel(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.5).astype(np.float32), cv2.CV_32F, *d) for d in ((1, 0), (0, 1))))
    grad = cv2.dilate(grad / (np.percentile(grad, 99) + 1e-6), np.ones((5, 5), np.uint8))
    for m in maps:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < 0.12 * w * h or area > 0.985 * w * h:
                continue
            hull = cv2.convexHull(c)
            for e in (0.015, 0.025, 0.04, 0.06):
                q = cv2.approxPolyDP(hull, e * cv2.arcLength(hull, True), True)
                if len(q) == 4:
                    pts = q.reshape(4, 2).astype(np.float64)
                    solid = area / max(1.0, cv2.contourArea(q))
                    line = np.zeros((h, w), np.uint8)
                    cv2.polylines(line, [q], True, 255, 2)
                    edge = float(np.clip(grad[line > 0], 0, 1).mean())
                    touch = np.mean([(x < 3) or (x > w - 4) or (y < 3) or (y > h - 4) for x, y in pts])
                    score = min(solid, 1 / max(solid, 1e-3)) * (0.35 + edge) * (1 - 0.6 * touch) * math.sqrt(cv2.contourArea(q) / (w * h))
                    if best is None or score > best[0]:
                        best = (score, pts)
                    break
    if best is None:
        return None
    return order(best[1]) * (p.w / w), best[0]


def order(q: np.ndarray) -> np.ndarray:
    """TL TR BR BL."""
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def focal(p: Pic) -> float:
    """Focal length in px: from the camera's note when there is one, else that of a phone."""
    try:
        mm = float(p.exif.get_ifd(0x8769).get(41989) or 0) if p.exif is not None else 0.0
    except (TypeError, ValueError, KeyError, SyntaxError):
        mm = 0.0
    return (mm / 36 if 8 <= mm <= 400 else 0.75) * max(p.w, p.h)


def quad_size(q: np.ndarray, w: int, h: int, foc: float | None = None) -> tuple[float, float]:
    """True width and height of a rectangle seen in perspective (Zhang & He), assuming square pixels and a centred lens."""
    top, bottom, left, right = (float(np.linalg.norm(q[a] - q[b])) for a, b in ((0, 1), (3, 2), (0, 3), (1, 2)))
    W, H = max(top, bottom), max(left, right)
    m1, m2, m4, m3 = (np.array([x - w / 2, y - h / 2, 1.0]) for x, y in q)  # TL TR BR BL
    k2 = np.dot(np.cross(m1, m4), m3) / (np.dot(np.cross(m2, m4), m3) or 1e-12)
    k3 = np.dot(np.cross(m1, m4), m2) / (np.dot(np.cross(m3, m4), m2) or 1e-12)
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    f2 = (foc or 0.75 * max(w, h)) ** 2  # used when the shape itself does not tell the focal length
    if abs(n2[2] * n3[2]) > 1e-6:
        g = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
        if (0.55 * max(w, h)) ** 2 < g < (3.5 * max(w, h)) ** 2:
            f2 = g
    a = np.diag([1 / f2, 1 / f2, 1.0])
    r = math.sqrt((n2 @ a @ n2) / (n3 @ a @ n3))
    if not 0.35 < r / (W / H) < 2.9:
        r = W / H
    return (W, W / r) if W / r >= H else (H * r, H)


PAPERS = {"A4": 210 / 297, "US Letter": 8.5 / 11, "3:4": 3 / 4, "2:3": 2 / 3, "16:9": 9 / 16}


def keystone(p: Pic) -> tuple[np.ndarray | None, str]:
    """Homography that makes converging upright lines parallel."""
    s = p.small(1200)
    f = p.w / s.shape[1]
    seg = segments(cv2.GaussianBlur(luma(s).astype(np.float32), (0, 0), 1.0)) * f
    if len(seg) < 4:
        return None, "too few lines"
    d = seg[:, 2:] - seg[:, :2]
    ang = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    ang = np.where(ang > 90, ang - 180, np.where(ang < -90, ang + 180, ang))
    up = np.abs(ang) < 28
    seg, d = seg[up], d[up]
    if len(seg) < 4:
        return None, "too few upright lines"
    n = np.linalg.norm(d, axis=1)
    c = np.array([p.w / 2, p.h / 2])
    P0, P1 = (np.column_stack([(seg[:, i : i + 2] - c) / p.h, np.ones(len(seg))]) for i in (0, 2))
    L = np.cross(P0, P1)
    L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True)
    mid = (P0 + P1) / 2
    dirs = d / n[:, None]
    rng = np.random.default_rng(3)
    best, vp = 0.0, None
    w = np.minimum(n / p.h, 0.6)
    pw = w / w.sum()
    for _ in range(600):
        i, j = rng.choice(len(L), 2, replace=False, p=pw)
        v = np.cross(L[i], L[j])
        if np.linalg.norm(v) < 1e-9:
            continue
        # direction from each segment's middle to the candidate point
        t = v[None, :2] - mid[:, :2] * v[2]
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        err = np.degrees(np.arccos(np.clip(np.abs((t * dirs).sum(1)), 0, 1)))
        sc = float((w * np.clip(1 - err / 1.2, 0, 1)).sum())
        if sc > best:
            best, vp = sc, v
    if vp is None or best < 0.32 * float(w.sum()):
        return None, "the upright lines do not agree"
    for _ in range(4):  # refine on the lines that agree
        t = vp[None, :2] - mid[:, :2] * vp[2]
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        err = np.degrees(np.arccos(np.clip(np.abs((t * dirs).sum(1)), 0, 1)))
        q = w * (err < 1.2)
        _, _, vt = np.linalg.svd(L * np.sqrt(q)[:, None])
        vp = vt[-1]
    if abs(vp[1]) < 1e-9:
        return None, "the lines are not upright"
    vp = vp / vp[1]  # (x, 1, w): x is the lean of the middle, w the convergence per picture height
    lean, conv = float(vp[0]), float(vp[2])
    if abs(conv) > 0.75:
        return None, "the perspective is too steep to correct cleanly"
    # send the vanishing point to (0, 1, 0): first undo the lean by rotation, then the convergence
    a = math.atan2(lean, 1.0)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    v2 = R @ vp
    K = np.array([[1, 0, 0], [0, 1, 0], [0, -v2[2] / v2[1], 1.0]])
    foc = focal(p) / p.h  # a tilted camera also squeezes the height
    sy = 1 / math.cos(math.atan(abs(v2[2] / v2[1]) * foc))
    K = np.diag([1, min(sy, 1.35), 1]) @ K
    unit = np.array([[1 / p.h, 0, -c[0] / p.h], [0, 1 / p.h, -c[1] / p.h], [0, 0, 1]])
    H = np.linalg.inv(unit) @ K @ R @ unit
    deg = math.degrees(math.atan(abs(conv) * p.w / p.h / 2)) * 2
    return H, f"upright lines converged by {deg:.1f}° across the frame and leaned {math.degrees(a):+.1f}°"


def fit_inside(H: np.ndarray, w: int, h: int, r: float) -> tuple[np.ndarray, int, int]:
    """Largest window of aspect r inside the warped picture, as an extra translation."""
    c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]]) @ H.T
    q = c[:, :2] / c[:, 2:]
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    f = 500 / max(x1 - x0, y1 - y0)
    m = np.zeros((int((y1 - y0) * f) + 3, int((x1 - x0) * f) + 3), np.uint8)
    cv2.fillConvexPoly(m, np.round((q - [x0, y0]) * f).astype(np.int32), 1)
    acc = cv2.integral(m)
    mh, mw = m.shape
    lo, hi, best = 8.0, float(min(mw, mh * r)), (0, 0, 8.0)
    cy, cx = mh / 2, mw / 2
    while hi - lo > 0.5:
        z = (lo + hi) / 2
        ww, hh = int(z), max(1, int(z / r))
        ok = None
        if ww < mw and hh < mh:
            full = acc[hh:, ww:] - acc[:-hh, ww:] - acc[hh:, :-ww] + acc[:-hh, :-ww] >= ww * hh
            if full.any():
                ys, xs = np.nonzero(full)
                k = int(np.argmin((ys + hh / 2 - cy) ** 2 + (xs + ww / 2 - cx) ** 2))
                ok = (int(xs[k]), int(ys[k]), z)
        if ok:
            lo, best = z, ok
        else:
            hi = z
    x, y, z = best
    pad = 1.5  # raster rounding
    W, h2 = (z - 2 * pad) / f, (z / r - 2 * pad) / f
    shift = np.array([[1, 0, -(x0 + (x + pad) / f)], [0, 1, -(y0 + (y + pad) / f)], [0, 0, 1]])
    return shift @ H, max(1, int(W)), max(1, int(h2))


@step("perspective", "geometry", "Straighten converging lines, or flatten a sheet, sign or screen", {
    "mode": E(None, ["buildings", "document"], "what to detect; default buildings, corners or sliders when given"), "corners": T("points", desc="[[x, y] x4] of a real rectangle: top left, top right, bottom right, bottom left"),
    "vertical": N(0, -100, 100, "manual keystone"), "horizontal": N(0, -100, 100), "aspect": T("any", desc="shape of the flattened rectangle"), "keep": T("bool", False, desc="keep everything, with empty corners"),
}, alias={"auto": "mode"})  # fmt: skip
def perspective(p: Pic, o: dict[str, Any]) -> str:
    if o["corners"] or o["mode"] == "document":
        if o["corners"]:
            q = p.points(o["corners"], "perspective.corners")
            if len(q) != 4:
                raise UserError("perspective.corners needs exactly 4 points")
            q, said = order(q), "the given corners"
        else:
            got = quad(p)
            if got is None or got[1] < 0.16:
                return "no sheet or screen with four clear corners found, left as it was (pass 'corners')"
            q, said = got[0] + (got[0].mean(0) - got[0]) * 0.006, "a sheet found at " + ", ".join(f"({x:.0f}, {y:.0f})" for x, y in got[0])
        W, H = quad_size(q, p.w, p.h, focal(p))
        if o["mode"] == "document" and not o["aspect"]:
            name, pr = min(PAPERS.items(), key=lambda v: abs(math.log(min(W, H) / max(W, H) / v[1])))
            if abs(math.log(min(W, H) / max(W, H) / pr)) < 0.035 and name in ("A4", "US Letter"):
                r = pr if W < H else 1 / pr
                W, H = (W, W / r) if W / r > H else (H * r, H)
                said += f", {name} shape"
        if o["aspect"]:
            r = ratio(o["aspect"], p, "perspective.aspect")
            W, H = (W, W / r) if W / r > H else (H * r, H)
        f = min(1.0, 16000 / max(W, H))
        w, h = max(2, round(W * f)), max(2, round(H * f))
        m = cv2.getPerspectiveTransform(q.astype(np.float32), np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
        p.a = warp(p.a, m, w, h)
        p.a[..., 3] = np.where(p.a[..., 3] > 0.5, 1, p.a[..., 3]) if p.a[..., 3].min() < 1 else 1
        return f"flattened {said} to {w}x{h}"
    if o["vertical"] or o["horizontal"]:
        v, z = o["vertical"] / 100 * 0.45, o["horizontal"] / 100 * 0.45
        c = np.array([[1, 0, -p.w / 2], [0, 1, -p.h / 2], [0, 0, 1.0]])
        K = np.array([[1, 0, 0], [0, 1, 0], [z / p.w, v / p.h, 1.0]])
        H2, said = np.linalg.inv(c) @ K @ c, f"vertical {o['vertical']:+.0f}, horizontal {o['horizontal']:+.0f}"
    else:
        got2, said = keystone(p)
        if got2 is None:
            return f"left as it was: {said}"
        H2 = got2
    was = float(p.a[..., 3].min())
    if o["keep"]:
        q = np.array([[0, 0, 1], [p.w, 0, 1], [p.w, p.h, 1], [0, p.h, 1.0]]) @ H2.T
        xy = q[:, :2] / q[:, 2:]
        (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
        M, w, h = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ H2, min(16000, int(x1 - x0)), min(16000, int(y1 - y0))
    else:
        M, w, h = fit_inside(H2, p.w, p.h, ratio(o["aspect"], p) if o["aspect"] else p.w / p.h)
        if w * h < 0.25 * p.w * p.h:
            return f"left as it was: {said}, and correcting that would cost {100 - 100 * w * h / (p.w * p.h):.0f}% of the picture (use keep: true or corners)"
    p.a = warp(p.a, M, w, h)
    if not o["keep"] and was > 0.999:
        p.a[..., 3] = 1
    return f"{said}; corrected to {w}x{h}"


# --------------------------------------------------------------------------- size


@step("resize", "geometry", "Change the pixel size, keeping the proportions unless both sides are given with fit stretch", {
    "width": T("int", None, 1, 60000), "height": T("int", None, 1, 60000), "long_side": T("int", None, 1, 60000), "short_side": T("int", None, 1, 60000), "percent": N(None, 0.1, 1600), "megapixels": N(None, 0.01, 500),
    "fit": E("inside", ["inside", "cover", "stretch"], "with width and height: fit inside, crop to cover, or stretch"), "upscale": T("bool", True, desc="false never enlarges"),
    "resampling": E("auto", ["auto", "lanczos", "bicubic", "bilinear", "nearest", "area"]), "sharpen": T("bool", True, desc="output sharpening after a strong reduction"), "focus": T("any", "subject", desc="for cover"),
}, alias={"w": "width", "h": "height", "max_side": "long_side", "scale": "percent", "method": "resampling"})  # fmt: skip
def resize(p: Pic, o: dict[str, Any]) -> str:
    w, h, was = p.w, p.h, f"{p.w}x{p.h}"
    if o["width"] and o["height"]:
        W, H = o["width"], o["height"]
        if o["fit"] == "cover":
            (x0, y0, x1, y1), _ = crop_window(p, W / H, o["focus"], None)
            p.a = p.a[y0:y1, x0:x1].copy()
        elif o["fit"] == "inside":
            f = min(W / w, H / h)
            W, H = round(w * f), round(h * f)
    elif any(o[k] for k in ("width", "height", "long_side", "short_side", "percent", "megapixels")):
        f = (
            o["width"] / w if o["width"] else o["height"] / h if o["height"] else o["long_side"] / max(w, h) if o["long_side"] else o["short_side"] / min(w, h) if o["short_side"]
            else o["percent"] / 100 if o["percent"] else math.sqrt(o["megapixels"] * 1e6 / (w * h))
        )  # fmt: skip
        W, H = (o["width"] or round(w * f)), (o["height"] or round(h * f))
    else:
        raise UserError("resize needs width, height, long_side, short_side, percent or megapixels")
    W, H = max(1, W), max(1, H)
    if not o["upscale"] and (W > p.w or H > p.h):
        return f"kept at {p.w}x{p.h}: it is already smaller than {W}x{H}"
    if W * H > 600e6:
        raise UserError(f"{W}x{H} is over 600 megapixels")
    f = W / p.w
    p.a = scale_to(p.a, W, H, o["resampling"])
    if o["sharpen"] and f < 0.6 and o["resampling"] != "nearest":
        crisp(p, 0.22)
    return f"resized {was} to {W}x{H}" + (f" ({f:.2f}x enlargement; 'upscale' looks better)" if f > 1.6 else "")


def crisp(p: Pic, amount: float) -> None:
    """Pixel-level sharpening after a reduction, limited so that edges get no halo."""
    y = luma(p.a).astype(np.float32)
    d = y - cv2.GaussianBlur(y, (0, 0), 0.7)
    lo, hi = cv2.erode(y, np.ones((3, 3), np.uint8)), cv2.dilate(y, np.ones((3, 3), np.uint8))
    n = np.clip(y + d * amount * 2.2, lo - 0.012, hi + 0.012)
    p.a = np.dstack([np.maximum(p.a[..., :3] + (n - y)[..., None], 0), p.a[..., 3]])


@step("canvas", "geometry", "Extend the picture to an aspect or size without cropping", {
    "aspect": T("any"), "width": T("int", None, 1, 60000), "height": T("int", None, 1, 60000), "padding": T("any", 0, desc="share of the short side, or [x, y] shares"),
    "fill": T("any", "#FFFFFF", desc="colour, 'blur', 'mirror', 'transparent', 'auto' (edge colour) or a list of gradient colours"), "angle": N(90, -360, 360, "of the gradient"), "position": T("point", [0.5, 0.5], desc="where the picture sits, 0..1"),
}, alias={"color": "fill", "background": "fill", "margin": "padding"})  # fmt: skip
def canvas(p: Pic, o: dict[str, Any]) -> str:
    was = f"{p.w}x{p.h}"
    pad = o["padding"]
    px, py = (pad if isinstance(pad, (list, tuple)) else (pad, pad)) if pad else (0, 0)
    side = min(p.w, p.h)
    W, H = p.w + 2 * px * side, p.h + 2 * py * side
    if o["width"] and o["height"]:
        f = min(o["width"] / W, o["height"] / H)
        if f < 1:
            p.a = scale_to(p.a, round(p.w * f), round(p.h * f))
        W, H = o["width"], o["height"]
    elif o["aspect"]:
        r = ratio(o["aspect"], p, "canvas.aspect")
        W, H = (W, W / r) if W / H > r else (H * r, H)
    W, H = max(p.w, round(W)), max(p.h, round(H))
    x, y = round((W - p.w) * float(np.clip(o["position"][0], 0, 1))), round((H - p.h) * float(np.clip(o["position"][1], 0, 1)))
    from .compose import backdrop

    bg = backdrop(p, o["fill"], W, H, (x, y), o["angle"])
    top = p.a
    al = top[..., 3:]
    q = bg[y : y + p.h, x : x + p.w]
    oa = al + q[..., 3:] * (1 - al)
    bg[y : y + p.h, x : x + p.w] = np.concatenate([(top[..., :3] * al + q[..., :3] * q[..., 3:] * (1 - al)) / np.maximum(oa, 1e-6), oa], -1)
    p.a = bg
    return f"extended {was} to {W}x{H}"


@step("trim", "geometry", "Cut away empty or single-colour borders", {"tolerance": N(0.04, 0, 1), "margin": N(0, 0, 1, "air to leave, as a share of the content")})
def trim(p: Pic, o: dict[str, Any]) -> str:
    a = p.a
    if a[..., 3].min() < 0.02:
        m = a[..., 3] > 0.02
    else:
        ref = np.median(np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]), 0)[:3]
        m = np.abs(a[..., :3] - ref).max(-1) > o["tolerance"]
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if not m.any():
        return "nothing to trim"
    xs, ys = np.nonzero(m.any(0))[0], np.nonzero(m.any(1))[0]
    g = o["margin"] * max(xs[-1] - xs[0], ys[-1] - ys[0])
    x0, y0, x1, y1 = max(0, int(xs[0] - g)), max(0, int(ys[0] - g)), min(p.w, int(xs[-1] + 1 + g)), min(p.h, int(ys[-1] + 1 + g))
    was = f"{p.w}x{p.h}"
    p.a = a[y0:y1, x0:x1].copy()
    return f"trimmed {was} to {p.w}x{p.h}"


@step("upscale", "geometry", "Enlarge with new detail", {"factor": N(2, 1.05, 8), "method": E("auto", ["auto", "ai", "lanczos"]), "denoise": N(None, 0, 1, "how much compression noise to clean")}, alias={"scale": "factor"})  # fmt: skip
def upscale(p: Pic, o: dict[str, Any]) -> str:
    f, was = o["factor"], f"{p.w}x{p.h}"
    W, H = round(p.w * f), round(p.h * f)
    if W * H > 400e6:
        raise UserError(f"{W}x{H} is over 400 megapixels", "Use a smaller factor")
    why = ""
    if o["method"] != "lanczos":
        try:
            par: dict[str, Any] = {"factor": float(np.clip(f, 1.25, 4))}
            if o["denoise"] is not None:
                par["denoise"] = o["denoise"]
            ans = see.ask(p, "upscale", par)
            from ..media.images import load_image

            b = np.array(load_image(ans.assets[0].path), np.float32)
            al = scale_to(p.a[..., 3], b.shape[1], b.shape[0]) if p.a[..., 3].min() < 0.999 else None
            if al is not None:
                b[..., 3] = al
            p.a = scale_to(b, W, H)
            return f"upscaled {was} to {W}x{H} with the super-resolution model"
        except UserError as e:  # no model, or more pixels than it takes
            if o["method"] == "ai":
                raise
            why = f" ({e.message}, so this is a classical enlargement)"
    a = p.a
    while W / a.shape[1] > 2.01:  # in steps, sharpening each one
        a = _grow2(a, a.shape[1] * 2, a.shape[0] * 2)
    p.a = _grow2(a, W, H)
    return f"enlarged {was} to {W}x{H}{why}"


def _grow2(a: np.ndarray, w: int, h: int) -> np.ndarray:
    b = scale_to(a, w, h, "lanczos")
    y = luma(b).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    n = y + (y - gauss(y, 1.1)) * 0.75
    n = np.clip(n, cv2.erode(y, k), cv2.dilate(y, k))  # sharper edges, no ringing
    b[..., :3] = np.maximum(b[..., :3] + (n - y)[..., None], 0)
    return b


@step("lens_correction", "geometry", "Distortion, dark corners and colour fringes", {
    "distortion": N(0, -100, 100, "plus corrects barrel, minus pincushion"), "vignetting": N(0, -100, 100, "plus brightens the corners"), "defringe": N(0, 0, 100, "purple and green lines at bright edges"),
    "red_cyan": N(0, -20, 20, "px"), "blue_yellow": N(0, -20, 20, "px"), "auto": T("bool", False, desc="measure colour fringes and remove them"),
})  # fmt: skip
def lens_correction(p: Pic, o: dict[str, Any]) -> str:
    said = []
    if o["auto"]:
        r, b = _fringes(p)
        if abs(r) + abs(b) > 0.15:
            p.a = _shift_channels(p.a, r, b)
            said.append(f"red channel scaled by {r:+.2f} px and blue by {b:+.2f} px at the corners")
        else:
            said.append("no lateral colour fringes measured")
    if o["red_cyan"] or o["blue_yellow"]:
        p.fx("chromatic_fix", red_cyan=o["red_cyan"], blue_yellow=o["blue_yellow"])
        said.append("channels shifted")
    if o["defringe"]:
        p.fx("defringe", purple=o["defringe"] / 100, green=o["defringe"] / 100 * 0.8)
        said.append(f"defringe {o['defringe']:.0f}")
    if o["distortion"]:
        k = o["distortion"] / 100 * 0.35
        p.a = _undistort(p.a, k)
        said.append(f"distortion {o['distortion']:+.0f}")
    if o["vignetting"]:
        p.fx("vignette_correct", amount=o["vignetting"] / 100 * 0.8, midpoint=0.15)
        said.append(f"corners {o['vignetting']:+.0f}")
    if not said:
        raise UserError("lens_correction needs distortion, vignetting, defringe, red_cyan, blue_yellow or auto")
    return ", ".join(said)


def _undistort(a: np.ndarray, k: float) -> np.ndarray:
    h, w = a.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = math.hypot(w, h) / 2
    x, y = (x + 0.5 - w / 2) / d, (y + 0.5 - h / 2) / d
    # plus k: samples further out towards the corners, which pulls a barrel straight; zoomed so no edge is empty
    r2 = x * x + y * y
    f = 1 - k * 0.5 + k * 0.5 * r2 if k > 0 else 1 + k * 0.5 * (r2 - min(w, h) ** 2 / (w * w + h * h))
    m = f * (1.0 if k > 0 else 1.0 / float(max(f[0, w // 2], f[h // 2, 0], f[0, 0], 1.0)))
    return np.maximum(cv2.remap(a, x * m * d + w / 2 - 0.5, y * m * d + h / 2 - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)


def _scaled(ch: np.ndarray, px: float) -> np.ndarray:
    """Zoom one channel so that the corners move by px."""
    h, w = ch.shape
    f = 1 + px / (math.hypot(w, h) / 2)
    m = np.array([[f, 0, (1 - f) * (w - 1) / 2], [0, f, (1 - f) * (h - 1) / 2]], np.float64)
    return cv2.warpAffine(ch, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _shift_channels(a: np.ndarray, r: float, b: float) -> np.ndarray:
    return np.dstack([np.maximum(_scaled(a[..., 0], r), 0), a[..., 1], np.maximum(_scaled(a[..., 2], b), 0), a[..., 3]]).astype(np.float32)


def _fringes(p: Pic) -> tuple[float, float]:
    """Radial scale error of red and blue against green, in px at the corners."""
    f = min(1.0, 2400 / max(p.w, p.h))
    s = cv2.resize(p.a[..., :3], (round(p.w * f), round(p.h * f)), interpolation=cv2.INTER_AREA) if f < 1 else p.a[..., :3]
    edge = lambda c: c - cv2.GaussianBlur(c, (0, 0), 3)
    h, w = s.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    wt = np.clip(np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) - 0.45, 0, 1)
    g = edge(s[..., 1])
    out = []
    for i in (0, 2):
        best = []
        c = edge(s[..., i])
        n = math.sqrt(float((g * g * wt).sum())) + 1e-6
        steps = np.arange(-3, 3.01, 0.5)
        for d in steps:
            z = _scaled(c, float(d))
            best.append(float((z * g * wt).sum()) / (n * math.sqrt(float((z * z * wt).sum())) + 1e-9))
        j = int(np.clip(np.argmax(best), 1, len(best) - 2))
        q0, q1, q2 = best[j - 1 : j + 2]
        out.append((float(steps[j]) + 0.25 * (q0 - q2) / (q0 - 2 * q1 + q2 - 1e-9)) / f if max(best) > 0.5 else 0.0)
    return out[0], out[1]

