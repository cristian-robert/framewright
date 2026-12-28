"""Steps that join several shots of one scene: bracketed exposures, panoramas, focus stacks."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from .base import Pic, bgr8, lin, luma, scale_to
from .schema import E, N, T, step


def align(ref: np.ndarray, img: np.ndarray, exposure: bool) -> tuple[np.ndarray, float]:
    """Homography that brings img onto ref (full-size px), and how far it moves the corners."""
    h, w = ref.shape[:2]
    f = min(1.0, 1100 / max(w, h))
    g = []
    for a in (ref, img):
        y = luma(cv2.resize(np.clip(a[..., :3], 0, 1), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)).astype(np.float32)
        if exposure:  # equal brightness order survives an exposure change
            y = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.equalizeHist((y * 255).astype(np.uint8))).astype(np.float32) / 255
        g.append((np.clip(y, 0, 1) * 255).astype(np.uint8))
    H = np.eye(3)
    orb = cv2.SIFT_create(4000) if hasattr(cv2, "SIFT_create") else cv2.ORB_create(4000)
    (k0, d0), (k1, d1) = (orb.detectAndCompute(x, None) for x in g)
    if d0 is not None and d1 is not None and len(k0) > 12 and len(k1) > 12:
        pairs = cv2.BFMatcher(cv2.NORM_L2 if d0.dtype == np.float32 else cv2.NORM_HAMMING).knnMatch(d1, d0, 2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.72 * m[1].distance]
        if len(good) >= 12:
            a = np.array([k1[m.queryIdx].pt for m in good], np.float32)
            b = np.array([k0[m.trainIdx].pt for m in good], np.float32)
            got, ok = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
            if got is not None and ok.sum() > 12:
                H = got
    S = np.diag([f, f, 1.0])
    H = np.linalg.inv(S) @ H @ S
    c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]])
    q = c @ H.T
    move = float(np.abs(q[:, :2] / q[:, 2:] - c[:, :2]).max())
    if move > 0.12 * max(w, h):
        return np.eye(3), 0.0
    return H, move


def _same_size(ps: list[Pic], what: str) -> list[np.ndarray]:
    w, h = ps[0].w, ps[0].h
    out = []
    for q in ps:
        if abs(q.w / q.h - w / h) > 0.02:
            raise UserError(f"{what}: {q.path.name} is {q.w}x{q.h}, not the shape of {ps[0].path.name} ({w}x{h})")
        out.append(scale_to(q.a, w, h))
    return out


def _onto(ref: np.ndarray, imgs: list[np.ndarray], i0: int, exposure: bool) -> tuple[list[np.ndarray], float]:
    h, w = ref.shape[:2]
    out, most = [], 0.0
    for i, a in enumerate(imgs):
        if i == i0:
            out.append(a)
            continue
        H, move = align(ref, a, exposure)
        most = max(most, move)
        out.append(np.maximum(cv2.warpPerspective(a, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0) if move > 0.15 else a)
    return out, most


def _edge_crop(a: np.ndarray, move: float) -> np.ndarray:
    n = int(np.ceil(move)) if 0.5 < move < 0.08 * min(a.shape[:2]) else 0
    return a[n : a.shape[0] - n, n : a.shape[1] - n].copy() if n else a


@step("hdr_merge", "join", "Bracketed exposures into one picture with detail everywhere", {"align": T("bool", True), "deghost": T("bool", True, desc="take moving things from one frame"), "strength": N(1, 0, 1, "detail in shadows and highlights")}, joins=True)  # fmt: skip
def hdr_merge(p: Pic, o: dict[str, Any]) -> str:
    ps = p.group or [p]
    if not 2 <= len(ps) <= 12:
        raise UserError(f"hdr_merge needs 2 to 12 exposures of one scene, got {len(ps)}", 'Pass them as a list in "input"')
    imgs = _same_size(ps, "hdr_merge")
    lum = [float(luma(a).mean()) for a in imgs]
    order = np.argsort(lum)
    mid = int(order[len(order) // 2])
    if max(lum) - min(lum) < 0.04:
        raise UserError("hdr_merge: these pictures have the same brightness, so they are not an exposure bracket", "Use focus_stack or panorama if that is what they are")
    move = 0.0
    if o["align"]:
        imgs, move = _onto(imgs[mid], imgs, mid, True)
    ref = imgs[mid]
    weights = []
    ry = lin(np.clip(ref[..., :3], 0, 1))
    for i, a in enumerate(imgs):
        c = np.clip(a[..., :3], 0, 1)
        y = luma(c)
        well = np.exp(-((c - 0.5) ** 2) / (2 * 0.22**2)).prod(-1)
        detail = np.abs(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F, ksize=3))
        sat = c.std(-1)
        w = (well + 0.002) * (0.12 + cv2.GaussianBlur(detail, (0, 0), 2)) * (0.45 + sat)
        if o["deghost"] and i != mid:  # where both are well exposed, they must agree after matching the exposure
            q = lin(c)
            ok = (y > 0.08) & (y < 0.9) & (luma(np.clip(ref[..., :3], 0, 1)) > 0.08) & (luma(np.clip(ref[..., :3], 0, 1)) < 0.9)
            gain = float(np.median(luma(ry)[ok] / np.maximum(luma(q)[ok], 1e-4))) if ok.sum() > 100 else 1.0
            d = np.abs(np.log2((luma(q) * gain + 0.01) / (luma(ry) + 0.01)))
            d = cv2.GaussianBlur(np.where(ok, d, 0).astype(np.float32), (0, 0), max(2.0, min(y.shape) / 300))
            w = w * np.exp(-((d / 0.45) ** 4))
        weights.append(w.astype(np.float32) + 1e-6)
    tot = sum(weights)
    out = _pyramid([a[..., :3] for a in imgs], [w / tot for w in weights])
    if o["strength"] < 1:
        out = ref[..., :3] + (out - ref[..., :3]) * o["strength"]
    lo, hi = np.percentile(luma(out)[::4, ::4], [0.3, 99.7])
    out = (out - lo * 0.7) / max(0.3, min(1.05, hi / 0.97) - lo * 0.7)
    p.a = _edge_crop(np.dstack([np.clip(out, 0, None), np.ones(out.shape[:2], np.float32)]).astype(np.float32), move)
    return f"{len(ps)} exposures merged ({', '.join(f'{lum[i] * 100:.0f}%' for i in order)} bright), aligned by up to {move:.1f} px, {p.w}x{p.h}"


def _pyramid(imgs: list[np.ndarray], ws: list[np.ndarray]) -> np.ndarray:
    """Blend in frequency bands, so weights can change quickly without seams."""
    n = max(1, int(np.log2(min(ws[0].shape))) - 2)
    acc: list[Any] = [0.0] * (n + 1)
    for a, w in zip(imgs, ws):
        g, gw = a.astype(np.float32), w.astype(np.float32)
        for i in range(n):
            d = cv2.pyrDown(g)
            up = cv2.pyrUp(d, dstsize=(g.shape[1], g.shape[0]))
            acc[i] = acc[i] + (g - up) * gw[..., None]
            g, gw = d, cv2.pyrDown(gw)
        acc[n] = acc[n] + g * gw[..., None]
    out = acc[n]
    for i in range(n - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc[i].shape[1], acc[i].shape[0])) + acc[i]
    return out


@step("focus_stack", "join", "Shots focused at different distances into one that is sharp throughout", {"align": T("bool", True), "smooth": N(0.5, 0, 1, "higher avoids patchy borders")}, joins=True)
def focus_stack(p: Pic, o: dict[str, Any]) -> str:
    ps = p.group or [p]
    if not 2 <= len(ps) <= 60:
        raise UserError(f"focus_stack needs 2 to 60 shots, got {len(ps)}", 'Pass them as a list in "input"')
    imgs = _same_size(ps, "focus_stack")
    move = 0.0
    i0 = len(imgs) // 2
    if o["align"]:
        imgs, move = _onto(imgs[i0], imgs, i0, False)
    s = max(1.2, min(imgs[0].shape[:2]) / 500 * (0.4 + 1.6 * o["smooth"]))
    sharp = []
    for a in imgs:
        y = luma(a).astype(np.float32)
        d = y - cv2.GaussianBlur(y, (0, 0), 1.2)
        sharp.append(cv2.GaussianBlur(d * d, (0, 0), s))
    e = np.stack(sharp)
    e = e / (e.max(0) + 1e-9)
    w = e**8 + 1e-6
    w /= w.sum(0)
    out = _pyramid([a[..., :3] for a in imgs], list(w))
    share = [float((np.argmax(e, 0) == i).mean()) * 100 for i in range(len(imgs))]
    p.a = _edge_crop(np.dstack([np.clip(out, 0, None), np.ones(out.shape[:2], np.float32)]).astype(np.float32), move)
    return f"{len(ps)} shots stacked (sharpest part from each: {', '.join(f'{x:.0f}%' for x in share[:12])}), aligned by up to {move:.1f} px, {p.w}x{p.h}"


@step("panorama", "join", "Overlapping shots into one wide picture", {"crop": T("bool", True, desc="cut to a clean rectangle"), "mode": E("panorama", ["panorama", "scans"], "scans = flat documents")}, joins=True)
def panorama(p: Pic, o: dict[str, Any]) -> str:
    ps = p.group or [p]
    if not 2 <= len(ps) <= 40:
        raise UserError(f"panorama needs 2 to 40 overlapping shots, got {len(ps)}", 'Pass them as a list in "input"')
    f = min(1.0, (2.2e8 / sum(q.w * q.h for q in ps)) ** 0.5)
    imgs = [bgr8(q.a if f == 1 else scale_to(q.a, round(q.w * f), round(q.h * f))) for q in ps]
    st = cv2.Stitcher.create(cv2.Stitcher_PANORAMA if o["mode"] == "panorama" else cv2.Stitcher_SCANS)
    st.setPanoConfidenceThresh(0.7)
    cv2.setRNGSeed(1)
    try:
        code, pano = st.stitch(imgs)
    except cv2.error as e:
        code, pano = -1, None
        why = str(e).splitlines()[0]
    else:
        why = {1: "too little overlap", 2: "the shots do not line up", 3: "the camera could not be worked out"}.get(code, "unknown reason")
    if code != 0 or pano is None:
        raise UserError(f"The shots could not be stitched: {why}", "Neighbouring shots should overlap by a third and be taken from one spot")
    m = (pano.max(-1) > 0).astype(np.uint8)
    m = cv2.morphologyEx(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))[1:-1, 1:-1]
    a = pano[..., ::-1].astype(np.float32) / 255
    out = np.dstack([a, m.astype(np.float32)])
    full = f"{out.shape[1]}x{out.shape[0]}"
    if o["crop"]:
        x0, y0, x1, y1 = largest_rect(m)
        out = out[y0:y1, x0:x1].copy()
        out[..., 3] = 1
    used = len(st.component()) if hasattr(st, "component") else len(ps)
    p.a = out
    return f"{used} of {len(ps)} shots stitched to {full}" + (f", cut to {p.w}x{p.h}" if o["crop"] else "")


def largest_rect(m: np.ndarray) -> tuple[int, int, int, int]:
    """Largest all-ones rectangle (x0, y0, x1, y1)."""
    f = min(1.0, 700 / max(m.shape))
    s = cv2.resize(cv2.erode(m, np.ones((3, 3), np.uint8)), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else cv2.erode(m, np.ones((3, 3), np.uint8))
    h, w = s.shape
    run = np.zeros(w + 1, int)
    best = (0, 0, 0, w, h)
    for y in range(h):
        run[:w] = np.where(s[y] > 0, run[:w] + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            while stack and run[stack[-1]] >= run[x]:
                t = run[stack.pop()]
                l_ = stack[-1] + 1 if stack else 0
                if t * (x - l_) > best[0]:
                    best = (int(t * (x - l_)), l_, y - t + 1, x, y + 1)
            stack.append(x)
    _, x0, y0, x1, y1 = best
    return int(np.ceil(x0 / f)) + 1, int(np.ceil(y0 / f)) + 1, max(2, int(x1 / f) - 1), max(2, int(y1 / f) - 1)

