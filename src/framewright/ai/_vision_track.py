"""Sub-pixel point and planar tracking: optical flow for the guess, robust template alignment against the first frame for accuracy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._vision_util import Cuts

SIDE = 1600  # working size of the longer picture side


def _delta(p: np.ndarray, homography: bool) -> np.ndarray:
    if homography:
        return np.array([[1 + p[0], p[1], p[2]], [p[3], 1 + p[4], p[5]], [p[6], p[7], 1.0]])
    return np.array([[1 + p[0], -p[1], p[2]], [p[1], 1 + p[0], p[3]], [0, 0, 1.0]])


class Template:
    """A patch of a reference frame that can be aligned to other frames with sub-pixel accuracy.

    ``pose`` matrices map unit coordinates (patch centre 0, half size 1) to picture pixels.
    """

    def __init__(self, img: np.ndarray, pose: np.ndarray, homography: bool, cells: int = 72):
        import cv2

        self.h = homography
        corners = pose @ np.array([[-1, 1, 1, -1], [-1, -1, 1, 1], [1, 1, 1, 1.0]])
        corners = corners[:2] / corners[2]
        w = np.hypot(*(corners[:, 1] - corners[:, 0]))
        h = np.hypot(*(corners[:, 3] - corners[:, 0]))
        self.levels: list[tuple[Any, ...]] = []
        for div in (3, 1):
            n = max(w, h) / div
            step = max(1.0 * div, max(w, h) / (cells * 2.2 if div == 1 else cells / 1.6))
            nx, ny = max(8, round(w / step)), max(8, round(h / step))
            x, y = np.meshgrid((np.arange(nx) + 0.5) / nx * 2 - 1, (np.arange(ny) + 0.5) / ny * 2 - 1)
            sigma = 0.45 * step if step > 1.2 else 0.0
            t = self._sample(self._soft(img, sigma), pose, x, y)
            gy, gx = np.gradient(cv2.GaussianBlur(t, (3, 3), 0.6))
            gx, gy = gx * nx / 2, gy * ny / 2  # per unit coordinate
            if homography:
                j = np.stack([gx * x, gx * y, gx, gy * x, gy * y, gy, -(gx * x + gy * y) * x, -(gx * x + gy * y) * y], -1)
            else:
                j = np.stack([gx * x + gy * y, -gx * y + gy * x, gx, gy], -1)
            self.levels.append((x, y, t, j.reshape(-1, j.shape[-1]), sigma, n))
        self.contrast = float(self.levels[-1][2].std())

    @staticmethod
    def _soft(img: np.ndarray, sigma: float) -> np.ndarray:
        import cv2

        return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0.3 else img

    @staticmethod
    def _sample(img: np.ndarray, pose: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        import cv2

        d = pose[2, 0] * x + pose[2, 1] * y + pose[2, 2]
        d = np.where(np.abs(d) < 1e-6, 1e-6, d)
        u = ((pose[0, 0] * x + pose[0, 1] * y + pose[0, 2]) / d).astype(np.float32)
        v = ((pose[1, 0] * x + pose[1, 1] * y + pose[1, 2]) / d).astype(np.float32)
        return cv2.remap(img, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)

    def score(self, img: np.ndarray, pose: np.ndarray) -> float:
        x, y, t, _, sigma, _ = self.levels[-1]
        return self._residual(self._sample(self._soft(img, sigma), pose, x, y), t)[2]

    def align(self, img: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, float]:
        """Refined pose and how well the patch matches there (-1..1)."""
        score = -1.0
        for x, y, t, j, sigma, _ in self.levels:
            im = self._soft(img, sigma)
            for _ in range(18):
                w = self._sample(im, pose, x, y)
                r, wt, score = self._residual(w, t)
                jw = j * wt[:, None]
                a = jw.T @ j
                a[np.diag_indices_from(a)] *= 1 + 1e-6
                a[np.diag_indices_from(a)] += 1e-6
                try:
                    dp = np.linalg.solve(a, jw.T @ r)
                except np.linalg.LinAlgError:
                    return pose, -1.0
                if not np.isfinite(dp).all() or np.abs(dp).max() > 0.7:
                    return pose, -1.0
                pose = pose @ np.linalg.inv(_delta(dp, self.h))
                pose = pose / pose[2, 2]
                if np.abs(dp).max() < 2e-5:
                    break
        return pose, score

    @staticmethod
    def _residual(w: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        a, b = w.ravel(), t.ravel()
        da, db = a - a.mean(), b - b.mean()
        va, vb = float(da @ da), float(db @ db)
        ncc = float(da @ db) / (np.sqrt(va * vb) + 1e-9)
        gain = float(np.clip(np.sqrt(vb / (va + 1e-9)), 0.3, 3.0))
        r = da * gain - db
        s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 0.8
        u = np.clip(1 - (r / (4.7 * s)) ** 2, 0, None) ** 2  # occluded pixels stop counting
        k = float(u.sum()) + 1e-9
        ma, mb = float((u * a).sum() / k), float((u * b).sum() / k)
        ca, cb = a - ma, b - mb
        gain = float(np.clip((u * ca * cb).sum() / ((u * ca * ca).sum() + 1e-9), 0.3, 3.0))
        return ca * gain - cb, u, ncc


@dataclass
class Pose:
    pts: int
    t: float
    m: np.ndarray
    conf: float
    lost: bool = False


def _region(pose: np.ndarray, grow: float = 1.0) -> np.ndarray:
    c = pose @ np.array([[-grow, grow, grow, -grow], [-grow, -grow, grow, grow], [1, 1, 1, 1.0]])
    return (c[:2] / c[2]).T.astype(np.float32)


def _motion(prev: np.ndarray, cur: np.ndarray, pose: np.ndarray, homography: bool, grow: float) -> tuple[np.ndarray, float]:
    """Motion of the region between two frames from sparse optical flow, and the share of points that agree."""
    import cv2

    mask = np.zeros(prev.shape, np.uint8)
    cv2.fillConvexPoly(mask, _region(pose, grow).round().astype(np.int32), 255)
    p0 = cv2.goodFeaturesToTrack(prev, 160, 0.004, 4, mask=mask, blockSize=5)
    if p0 is None or len(p0) < 5:
        return np.eye(3), 0.0
    lk = {"winSize": (21, 21), "maxLevel": 4, "criteria": (3, 30, 0.01)}
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
    q0, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
    ok = (st.ravel() > 0) & (st2.ravel() > 0) & (np.linalg.norm((q0 - p0).reshape(-1, 2), axis=1) < 0.7)
    if ok.sum() < 5:
        return np.eye(3), 0.0
    a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if homography and ok.sum() >= 12:
        m, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.2, maxIters=2000, confidence=0.999)
    else:
        m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.2, maxIters=2000, confidence=0.999)
        m = np.vstack([m, [0, 0, 1]]) if m is not None else None
    if m is None:
        return np.eye(3), 0.0
    return m, float(inl.mean()) * min(1.0, ok.sum() / 12)


def _sane(new: np.ndarray, old: np.ndarray, size: tuple[int, int]) -> bool:
    import cv2

    a, b = _region(new), _region(old)
    if not np.isfinite(a).all() or not cv2.isContourConvex(a):
        return False
    r = cv2.contourArea(a) / max(1e-6, cv2.contourArea(b))
    return bool(0.6 < r < 1.6 and np.linalg.norm(a.mean(0) - b.mean(0)) < 0.25 * max(size))


def run(frames: Iterable[Any], first: np.ndarray, pose: np.ndarray, homography: bool, cuts: Cuts, through_cuts: bool, give_up: int, step: Any) -> tuple[list[Pose], float | None]:
    """Follow the patch through frames (gray, already in travel order). ``first`` is the reference picture."""
    ref = Template(first, pose, homography)
    ref_pose = pose
    recent: Template | None = None
    prev, prev_pose = first, pose
    speed = np.zeros(2)
    out: list[Pose] = []
    missing = 0
    clean: list[tuple[np.ndarray, np.ndarray]] = []
    grow = 1.0 if homography else 1.35
    for f in frames:
        img = f.img
        if cuts.push(f.t) and not through_cuts:
            return out, f.t
        step()
        h, w = img.shape
        good: np.ndarray | None = None
        conf = 0.0
        if missing == 0:
            m, share = _motion(prev, img, prev_pose, homography, grow)
            guess = m @ prev_pose if share > 0 else np.array([[1, 0, speed[0]], [0, 1, speed[1]], [0, 0, 1.0]]) @ prev_pose
            guess = guess / guess[2, 2]
            for tpl in (ref, recent):
                if tpl is None:
                    continue
                p, s = tpl.align(img, guess)
                if s > 0.6 and _sane(p, prev_pose, (w, h)) and (share < 0.3 or np.linalg.norm(p[:2, 2] - guess[:2, 2]) < 0.35 * np.linalg.norm(guess[:2, 0]) + 2):
                    good, conf = p, s
                    break
            if good is None and share > 0.5 and _sane(guess, prev_pose, (w, h)) and max(q.score(img, guess) for q in (ref, recent) if q) > 0.35:
                good, conf = guess, 0.45 * share
        else:
            # frames just before the loss may already show what covers the patch, so look for an older view
            old = clean[0] if clean else (first, ref_pose)
            good, conf = _search(ref, *old, img, prev_pose)
        c = good[:2, 2] if good is not None else None
        if good is None or c is None or not (-0.02 * w <= c[0] <= 1.02 * w and -0.02 * h <= c[1] <= 1.02 * h):
            missing += 1
            out.append(Pose(f.pts, f.t, prev_pose, 0.0, True))
            if missing > give_up:
                return out, None
            continue
        speed = good[:2, 2] - prev_pose[:2, 2] if missing == 0 else np.zeros(2)
        missing = 0
        out.append(Pose(f.pts, f.t, good, conf))
        if conf > 0.9:
            clean = [*clean[-4:], (img, good)]
        # a newer patch helps when the look has changed since the reference frame
        if conf < 0.85 and conf > 0.4 and (recent is None or len(out) % 12 == 0) and np.linalg.norm(good[:2, 0]) > 6:
            t2 = Template(img, good, homography)
            if t2.contrast > 0.5 * ref.contrast:
                recent = t2
        prev, prev_pose = img, good
    return out, None


def _search(ref: Template, seen: np.ndarray, seen_pose: np.ndarray, img: np.ndarray, last: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Look for a lost patch around where it was last seen, a little turned or resized if need be."""
    import cv2

    half = max(5, round(float(np.linalg.norm(seen_pose[:2, 0]) + np.linalg.norm(seen_pose[:2, 1])) / 2))
    k = min(1.0, 14 / half)  # small pictures make the wide search cheap
    r = max(5, round(half * k))
    h, w = img.shape
    c, at0 = last[:2, 2], seen_pose[:2, 2]
    reach = 0.2 * max(w, h) + half
    a, b = np.maximum(c - reach, 0).astype(int), np.minimum(c + reach, [w, h]).astype(int)
    win = cv2.resize(img[a[1] : b[1], a[0] : b[0]], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if min(win.shape) <= 2 * r + 2:
        return None, 0.0
    found: list[tuple[float, np.ndarray]] = []
    for turn in (0, -9, 9, -18, 18):
        for zoom in (1.0, 0.87, 1.15):
            m = cv2.getRotationMatrix2D((0, 0), turn, zoom * k)
            m[:, 2] = [r, r] - m[:, :2] @ at0
            tpl = cv2.warpAffine(seen, m, (2 * r + 1, 2 * r + 1), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
            _, best, _, at = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
            back = np.vstack([m, [0, 0, 1]])  # seen picture -> template
            place = np.array([[1 / k, 0, a[0] + at[0] / k], [0, 1 / k, a[1] + at[1] / k], [0, 0, 1.0]])
            found.append((best, place @ back @ seen_pose))
    for best, p in sorted(found, key=lambda q: -q[0])[:3]:
        if best < 0.55:
            break
        q, s = ref.align(img, p / p[2, 2])
        if s > 0.72 and np.linalg.norm(q[:2, 2] - p[:2, 2]) < half:
            return q, s
    return None, 0.0
