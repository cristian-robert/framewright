"""Finds how two pictures of the same thing lie on each other, so that a before and an after match point by point."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIDE = 1400  # px of the longer side the search works on
SAME = 0.0004  # a shift of less than this share of the picture is no shift


@dataclass
class Fit:
    """warp takes a point of the first picture (0..1) to the same point in the second (0..1)."""

    warp: np.ndarray
    model: str  # same | move | turn | tilt
    share: float  # share of matching details that agree
    off: float  # what is left between them, as a share of the longer side
    moved: float  # how far apart the pictures were, as a share of the longer side


def _gray(a: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2GRAY) if a.ndim == 3 else a
    k = SIDE / max(g.shape)
    return cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g


def _even(g: np.ndarray) -> np.ndarray:
    """Local contrast, so that a darker or recoloured picture still has the same details."""
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def _corners(h: np.ndarray, w: int, hh: int) -> np.ndarray:
    p = np.array([[[0, 0], [w, 0], [w, hh], [0, hh]]], np.float32)
    return cv2.perspectiveTransform(p, h)[0]


def fit(a: np.ndarray, b: np.ndarray) -> Fit | None:
    """None when the pictures do not show the same thing from about the same place."""
    ga, gb = _gray(a), _gray(b)
    sift = cv2.SIFT_create(6000, contrastThreshold=0.02)
    ka, da = sift.detectAndCompute(_even(ga), None)
    kb, db = sift.detectAndCompute(_even(gb), None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    pairs = [m for m, n in (q for q in cv2.BFMatcher().knnMatch(da, db, k=2) if len(q) == 2) if m.distance < 0.76 * n.distance]
    if len(pairs) < 14:
        return None
    pa, pb = np.array([ka[m.queryIdx].pt for m in pairs], np.float32), np.array([kb[m.trainIdx].pt for m in pairs], np.float32)
    ha, wa = ga.shape
    hb, wb = gb.shape
    h, ok = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, 2.5, maxIters=5000, confidence=0.999)
    if h is None or ok is None:
        return None
    good = ok.ravel().astype(bool)
    if good.sum() < 14 or good.mean() < 0.2:
        return None
    spread = cv2.contourArea(cv2.convexHull(pa[good])) / (wa * ha)
    if spread < 0.08:  # one matching corner says nothing about the rest
        return None
    ident = np.diag([wb / wa, hb / ha, 1.0])
    left = lambda m: float(np.sqrt(np.mean(np.sum((cv2.perspectiveTransform(pa[good][None], m)[0] - pb[good]) ** 2, 1))))  # noqa: E731
    best, model, err = h, "tilt", left(h)
    sim, _ = cv2.estimateAffinePartial2D(pa[good], pb[good], method=cv2.LMEDS)
    if sim is not None:  # the simplest movement that explains it as well: four numbers are steadier than eight
        m = np.vstack([sim, [0, 0, 1]])
        if left(m) <= err * 1.12 + 0.03:
            best, model, err = m, "turn" if abs(np.degrees(np.arctan2(m[1, 0], m[0, 0]))) > 0.05 else "move", left(m)
    if left(ident) <= max(0.35, err * 1.1):
        best, model = ident, "same"
    away = _corners(best, wa, ha) - np.array([[0, 0], [wb, 0], [wb, hb], [0, hb]], np.float32)
    moved = float(np.linalg.norm(away, axis=1).max()) / max(wb, hb)
    d = np.linalg.det(best[:2, :2]) * (wa * ha) / (wb * hb)
    if moved > 0.55 or not 0.25 < d < 4:
        return None
    half = lambda q: np.array([[1, 0, q], [0, 1, q], [0, 0, 1.0]])  # noqa: E731 - pixel 0 has its centre at 0.5
    norm = np.diag([1 / wb, 1 / hb, 1.0]) @ half(0.5) @ best @ half(-0.5) @ np.diag([wa, ha, 1.0])
    return Fit(norm / norm[2, 2], model, float(good.mean()), left(best) / max(wa, ha), 0.0 if model == "same" else moved)


def plain(wa: float, ha: float, wb: float, hb: float) -> np.ndarray:
    """Two pictures of other shapes without a match: the second covers the first, centred."""
    f = max(wa / wb, ha / hb)
    sx, sy = wa / (wb * f), ha / (hb * f)
    return np.array([[sx, 0, (1 - sx) / 2], [0, sy, (1 - sy) / 2], [0, 0, 1.0]])


def shared(warp: np.ndarray) -> list[float]:
    """The largest upright part of the first picture that lies fully inside the second."""
    inv = np.linalg.inv(warp)
    q = cv2.perspectiveTransform(np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], np.float64), inv)[0]
    x0, y0 = max(0.0, q[0, 0], q[3, 0]), max(0.0, q[0, 1], q[1, 1])
    x1, y1 = min(1.0, q[1, 0], q[2, 0]), min(1.0, q[2, 1], q[3, 1])
    edge = 0.0012
    return [round(float(v), 6) for v in (x0 + edge * (x0 > 1e-6), y0 + edge * (y0 > 1e-6), x1 - edge * (x1 < 1 - 1e-6), y1 - edge * (y1 < 1 - 1e-6))]
