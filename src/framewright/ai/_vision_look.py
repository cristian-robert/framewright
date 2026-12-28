"""Numbers that describe a picture or a shot: sharpness, colour, camera movement, framing."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._vision_util import gray, shrink


def linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def oklab(bgr: np.ndarray) -> np.ndarray:
    """8-bit BGR (any shape, last axis 3) to OKLab."""
    lin = linear(bgr[..., 2::-1].astype(np.float32) / 255)
    lms = np.cbrt(lin @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376], [0.0514459929, 0.1073969566, 0.6299787005]], np.float32))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662], [-0.0040720468, 0.4505937099, -0.8086757660]], np.float32)


def sharpness(g: np.ndarray) -> float:
    """Fine detail in the sharpest parts of the picture, 0 (soft) to about 1 (crisp); little affected by contrast."""
    import cv2

    s = shrink(g, 960).astype(np.float32)
    b = cv2.GaussianBlur(s, (0, 0), 1.6)
    fine, coarse = np.abs(s - b), np.abs(b - cv2.GaussianBlur(s, (0, 0), 4.0))
    n = 24
    h, w = s.shape
    f = cv2.resize(fine, (w // n, h // n), interpolation=cv2.INTER_AREA).ravel()
    c = cv2.resize(coarse, (w // n, h // n), interpolation=cv2.INTER_AREA).ravel()
    top = np.argsort(-c)[: max(4, len(c) // 6)]
    return float(np.clip((f[top] / (c[top] + 1.0)).mean() * 1.25, 0, 1))


def palette(bgr: np.ndarray, n: int = 5) -> list[dict[str, Any]]:
    """Dominant colours as hex with their share of the picture."""
    import cv2

    px = bgr[..., :3].reshape(-1, 3)
    if len(px) > 6000:
        px = px[:: len(px) // 6000]
    lab = oklab(px).astype(np.float32)
    lab[:, 1:] *= 2.2  # hue counts more than lightness
    cv2.setRNGSeed(7)
    _, lb, _ = cv2.kmeans(lab, min(n, len(lab)), None, (3, 20, 0.001), 2, cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()
    out = []
    for k in np.argsort(-np.bincount(lb.astype(int), minlength=n)):
        m = lb == k
        if m.mean() < 0.03:
            continue
        b, g, r = np.median(px[m], 0).astype(int)
        out.append({"color": f"#{r:02X}{g:02X}{b:02X}", "share": round(float(m.mean()), 2)})
    return out


def stats(bgr: np.ndarray) -> dict[str, Any]:
    """Statistics for matching two pictures. ``bgr`` is n x 3 or an image."""
    px = bgr[..., :3].reshape(-1, 3)
    lab = oklab(px)
    q = [1, 5, 25, 50, 75, 95, 99]
    v = px[:, ::-1].astype(np.float32) / 255
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    # near-neutral pixels tell the white balance
    neutral = (chroma < np.quantile(chroma, 0.3)) & (lab[:, 0] > 0.35) & (lab[:, 0] < 0.97)
    return {
        "oklab_mean": lab.mean(0).tolist(), "oklab_std": lab.std(0).tolist(), "oklab_cov": np.cov(lab.T).tolist(),
        "percentiles": {"at": q, **{c: np.percentile(v[:, i], q).tolist() for i, c in enumerate("rgb")}, "L": np.percentile(lab[:, 0], q).tolist()},
        "chroma_mean": float(chroma.mean()), "neutral": lab[neutral].mean(0).tolist() if neutral.sum() > 50 else None,
        "clipped": [float((px.max(1) <= 2).mean()), float((px.min(1) >= 253).mean())],
    }  # fmt: skip


def movement(a: np.ndarray, b: np.ndarray, dt: float) -> dict[str, float] | None:
    """Camera movement between two frames, per second: x and y in frame widths, zoom factor, roll in degrees; and how much else moves."""
    import cv2

    ga, gb = gray(shrink(a, 480)), gray(shrink(b, 480))
    p = cv2.goodFeaturesToTrack(ga, 300, 0.01, 8)
    if p is None or len(p) < 12:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(21, 21), maxLevel=4)
    r, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, winSize=(21, 21), maxLevel=4)
    ok = (st.ravel() > 0) & (st2.ravel() > 0) & (np.linalg.norm((r - p).reshape(-1, 2), axis=1) < 0.8)
    if ok.sum() < 12:
        return None
    x, y = p.reshape(-1, 2)[ok], q.reshape(-1, 2)[ok]
    m, inl = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=0.8, maxIters=1000)
    if m is None:
        return None
    h, w = ga.shape
    c = np.array([w / 2, h / 2])
    d = m[:, :2] @ c + m[:, 2] - c
    s = float(np.hypot(m[0, 0], m[1, 0]))
    rest = np.linalg.norm(x @ m[:, :2].T + m[:, 2] - y, axis=1)
    return {"x": -float(d[0]) / w / dt, "y": -float(d[1]) / w / dt, "zoom": float(s ** (1 / dt)), "roll": float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))) / dt, "other": float(np.quantile(rest, 0.85)) / w / dt, "agree": float(inl.mean())}


def camera_words(ms: list[dict[str, float]]) -> dict[str, Any]:
    """Name the camera movement of a shot from several measurements."""
    if not ms:
        return {"camera": "unknown", "speed": 0.0}
    g = lambda k: np.array([m[k] for m in ms])
    x, y, z = float(np.median(g("x"))), float(np.median(g("y"))), float(np.median(g("zoom")))
    names = []
    if abs(x) > 0.025:
        names.append("pan right" if x > 0 else "pan left")
    if abs(y) > 0.02:
        names.append("tilt down" if y > 0 else "tilt up")
    if abs(z - 1) > 0.025:
        names.append("push in" if z > 1 else "pull out")
    shake = float(np.mean(np.hypot(g("x") - x, g("y") - y)))
    if not names:
        names = ["handheld"] if shake > 0.03 else ["static"]
    elif shake > 0.08:
        names.append("shaky")
    return {"camera": ", ".join(names), "speed": round(float(np.hypot(x, y)), 3), "zoom_per_s": round(z, 3), "shake": round(shake, 3), "subject_motion": round(float(np.median(g("other"))), 3)}


def shot_size(face: float, body: float) -> str:
    """Framing from the height of the largest face and body as a share of the frame."""
    if face > 0.55:
        return "extreme close-up"
    if face > 0.3:
        return "close-up"
    if face > 0.17:
        return "medium close-up"
    if face > 0.09:
        return "medium"
    if face > 0.045:
        return "full"
    if face > 0 or body > 0:
        return "medium" if body > 0.85 and face == 0 else "wide"
    return "no people"
