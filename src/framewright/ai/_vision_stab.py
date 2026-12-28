"""Camera path of a shot, a smooth path inside the allowed crop, and rolling-shutter shear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._vision_io import Source
from ._vision_util import Cuts, gauss

SIDE = 1280


def corners(g: np.ndarray, mask: np.ndarray | None = None, n: int = 700) -> np.ndarray:
    """Features spread over the whole picture, so one busy area cannot decide the motion."""
    import cv2

    h, w = g.shape
    out = []
    rows, cols = 4, 6
    q = cv2.cornerMinEigenVal(g, 5)
    top = float(q.max())
    for r in range(rows):
        for c in range(cols):
            y0, y1, x0, x1 = r * h // rows, (r + 1) * h // rows, c * w // cols, (c + 1) * w // cols
            cell = q[y0:y1, x0:x1]
            thr = max(float(cell.max()) * 0.05, top * 2e-4)
            p = cv2.goodFeaturesToTrack(g[y0:y1, x0:x1], n // (rows * cols), 0.02, max(5, w // 160), mask=None if mask is None else mask[y0:y1, x0:x1], blockSize=5)
            if p is None:
                continue
            p = p.reshape(-1, 2)
            keep = cell[np.clip(p[:, 1].astype(int), 0, cell.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, cell.shape[1] - 1)] > thr
            out.append(p[keep] + [x0, y0])
    return np.concatenate(out).astype(np.float32).reshape(-1, 1, 2) if out else np.zeros((0, 1, 2), np.float32)


def matched(a: np.ndarray, b: np.ndarray, p: np.ndarray, guess: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Points of ``a`` found again in ``b`` with a forward-backward check."""
    import cv2

    if len(p) < 6:
        return np.zeros((0, 2)), np.zeros((0, 2))
    kw: dict[str, Any] = {"winSize": (25, 25), "maxLevel": 4, "criteria": (3, 40, 0.005)}
    if guess is not None:
        q0 = cv2.perspectiveTransform(p, guess).astype(np.float32)
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, q0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
        r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
    else:
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **kw)
        r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    ok = (st.ravel() > 0) & (st2.ravel() > 0) & (np.linalg.norm((r - p).reshape(-1, 2), axis=1) < 0.5)
    return p.reshape(-1, 2)[ok], q.reshape(-1, 2)[ok]


def similarity(x: np.ndarray, y: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dx, dy, angle, log scale) about the picture centre ``c`` and the inliers."""
    import cv2

    if len(x) < 6:
        return np.zeros(4), np.zeros(len(x), bool)
    m, inl = cv2.estimateAffinePartial2D(x - c, y - c, method=cv2.RANSAC, ransacReprojThreshold=1.2, maxIters=3000, confidence=0.999)
    if m is None:
        return np.zeros(4), np.zeros(len(x), bool)
    return np.array([m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0]), np.log(np.hypot(m[0, 0], m[1, 0]))]), inl.ravel() > 0


def mat(v: np.ndarray) -> np.ndarray:
    s, c = np.sin(v[2]) * np.exp(v[3]), np.cos(v[2]) * np.exp(v[3])
    return np.array([[c, -s, v[0]], [s, c, v[1]], [0, 0, 1.0]])


@dataclass
class Shot:
    first: int
    steps: list[np.ndarray] = field(default_factory=list)  # motion into each frame
    shear: list[tuple[float, float]] = field(default_factory=list)  # how x and y shift with the row, beyond the similarity
    direct: list[np.ndarray] = field(default_factory=list)  # 3x3 from the reference frame (lock mode)
    weak: int = 0


def analyse(src: Source, a: float, b: float | None, lock: bool, cut_times: list[float], step: Callable[[int], None]) -> tuple[list[Shot], tuple[int, int]]:
    """Camera motion of each shot at working size."""
    import cv2

    size = src.fit(SIDE)
    c = np.array(size, float) / 2
    cuts = Cuts(cut_times)
    shots: list[Shot] = []
    prev: Any = None
    key: Any = None
    key_pts: Any = None
    chain = np.eye(3)
    for f in src.frames(a, b, "gray", size):
        g = f.img
        if cuts.push(f.t) or prev is None:
            shots.append(Shot(f.i))
            shots[-1].steps.append(np.zeros(4))
            shots[-1].shear.append((0.0, 0.0))
            shots[-1].direct.append(np.eye(3))
            key, key_pts, chain = g, corners(g), np.eye(3)
        else:
            x, y = matched(prev, g, corners(prev))
            v, inl = similarity(x, y, c)
            s = shots[-1]
            if inl.sum() < 10:
                v = np.zeros(4)
                s.weak += 1
                s.shear.append((0.0, 0.0))
            else:
                xi, yi = x[inl] - c, y[inl] - c
                r = yi - (xi @ mat(v)[:2, :2].T + v[:2])
                row = xi[:, 1] / size[1]
                k = float((row * row).sum()) + 1e-9
                s.shear.append((float((r[:, 0] * row).sum()) / k, float((r[:, 1] * row).sum()) / k))
            s.steps.append(v)
            if lock:
                T = np.array([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1.0]])
                chain = T @ mat(v) @ np.linalg.inv(T) @ chain
                kx, ky = matched(key, g, key_pts, chain)
                if len(kx) >= 24:
                    m, ok = cv2.findHomography(kx, ky, cv2.USAC_MAGSAC, 1.5, maxIters=3000, confidence=0.999)
                    if m is not None and ok.sum() > 0.35 * len(key_pts) and ok.sum() > 20:
                        chain = m / m[2, 2]
                s.direct.append(chain.copy())
        prev = g
        step(f.i)
    return shots, size


def rolling(shot: Shot) -> float:
    """Read-out time of the sensor as a share of the frame time, found from how the shear follows the change of speed."""
    v = np.array(shot.steps)[:, :2]
    sh = np.array(shot.shear)
    if len(v) < 20:
        return 0.0
    # row y is taken r*y later: frame-to-frame motion at that row is x(t+1+ry) - x(t+ry), whose slope over y is r * (v[t+1] - v[t])
    dv = np.gradient(v, axis=0)
    num, den = float((sh * dv).sum()), float((dv * dv).sum()) + 1e-9
    r = num / den
    corr = num / (np.sqrt(den * float((sh * sh).sum())) + 1e-9)
    return float(np.clip(r, 0, 1)) if corr > 0.45 and r > 0.08 else 0.0


def tube(p: np.ndarray, sigma: float, lim: np.ndarray) -> np.ndarray:
    """Smoothest path that stays within ``lim`` of ``p``: least third-order change, solved by splitting."""
    from scipy.linalg import solveh_banded

    n = len(p)
    if n < 5:
        return np.repeat(p.mean(0, keepdims=True), n, 0)
    out = np.empty_like(p)
    w2, w3 = sigma**4 / 4, sigma**6 / 36

    def penalty() -> np.ndarray:
        ab = np.zeros((4, n))
        for order, w in ((2, w2), (3, w3)):
            if n <= order:
                continue
            d = np.array([1, -2, 1.0]) if order == 2 else np.array([-1, 3, -3, 1.0])
            for i in range(n - order):
                for j in range(order + 1):
                    for k in range(j, order + 1):
                        ab[3 - (k - j), i + k] += w * d[j] * d[k]
        return ab

    base = penalty()
    for k in range(p.shape[1]):
        x = gauss(p[:, k], sigma * 0.6)
        z = np.clip(x, p[:, k] - lim[k], p[:, k] + lim[k])
        if lim[k] <= 0:
            out[:, k] = p[:, k]
            continue
        # how far the free solution leaves the tube decides how stiff the split must be
        u = np.zeros(n)
        ab = base.copy()
        rho = 0.05
        ab[3] += rho + 1e-4
        for _ in range(160):
            x = solveh_banded(ab, rho * (z - u) + 1e-4 * p[:, k])
            z = np.clip(x + u, p[:, k] - lim[k], p[:, k] + lim[k])
            u += x - z
        out[:, k] = gauss(z, 0.8)
        out[:, k] = np.clip(out[:, k], p[:, k] - lim[k] * 1.02, p[:, k] + lim[k] * 1.02)
    return out


def covered(ms: list[np.ndarray], w: float, h: float) -> float:
    """Zoom about the centre that hides every border of the moved pictures."""
    c = np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1.0]])
    need = 1.0
    mid = np.array([w / 2, h / 2])
    for m in ms:
        q = m @ c
        q = (q[:2] / q[2]).T - mid
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            n = np.array([b[1] - a[1], a[0] - b[0]])
            n = n / (np.linalg.norm(n) + 1e-9)
            d = float(a @ n)  # distance from the centre to this edge
            reach = abs(n[0]) * w / 2 + abs(n[1]) * h / 2
            need = max(need, reach / max(1e-3, d if d > 0 else 1e-3))
    return need


def jitter(p: np.ndarray, fps: float, w: float, h: float) -> float:
    """RMS shake in pixels: what is left after taking out everything slower than about half a second."""
    if len(p) < 5:
        return 0.0
    q = np.stack([p[:, 0], p[:, 1], p[:, 2] * np.hypot(w, h) / 3, p[:, 3] * np.hypot(w, h) / 3], 1)
    r = q - gauss(q, fps * 0.18)
    return float(np.sqrt((r**2).sum(1).mean()))
