"""Fill holes: LaMa for stills, and for video the real background seen in other frames, with LaMa only where nothing else exists."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _vision_models as M
from ._vision_apple import coreml
from ._vision_io import Source
from ._vision_util import Cuts, Flow, gray, resize, smoothstep, warp

N = 800


def lama(img: np.ndarray, hole: np.ndarray, progress: M.Progress = None) -> np.ndarray:
    """``img`` 8-bit BGR of any size, ``hole`` bool; the whole picture as the model sees it, filled."""
    import cv2

    h, w = img.shape[:2]
    net = coreml(M.package("lama", progress), "gpu")
    x = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA if max(h, w) > N else cv2.INTER_CUBIC)
    m = (cv2.resize(hole.astype(np.uint8) * 255, (N, N), interpolation=cv2.INTER_AREA) > 8).astype(np.uint8) * 255
    x[m > 0] = 0  # this conversion does not blank the hole itself, and the old content would shine through
    out = net.run(image=np.dstack([x, np.full((N, N), 255, np.uint8)]), mask=m)["output"][..., :3]
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA if max(h, w) < N else cv2.INTER_CUBIC)


def groups(hole: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes of separate holes; close ones are treated together."""
    import cv2

    k = max(3, round(max(hole.shape) * 0.03)) | 1
    _, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hole.astype(np.uint8), np.ones((k, k), np.uint8)))
    out = []
    for x, y, w, h, _ in st[1:]:
        sub = hole[y : y + h, x : x + w]
        if sub.any():
            ys, xs = np.flatnonzero(sub.any(1)), np.flatnonzero(sub.any(0))
            out.append((x + int(xs[0]), y + int(ys[0]), x + int(xs[-1]) + 1, y + int(ys[-1]) + 1))
    return out


def around(b: tuple[int, int, int, int], w: int, h: int, grow: float, least: int) -> tuple[int, int, int, int]:
    """A larger window around a box, shifted to stay inside the picture."""
    s = max(least, round(max(b[2] - b[0], b[3] - b[1]) * grow))
    sw, sh = min(w, s), min(h, s)
    x = int(np.clip((b[0] + b[2]) / 2 - sw / 2, 0, w - sw))
    y = int(np.clip((b[1] + b[3]) / 2 - sh / 2, 0, h - sh))
    return x, y, x + sw, y + sh


def spread(v: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Continue a smooth field from where it is known into the rest."""
    import cv2

    k = min(1.0, 160 / max(known.shape))
    a = cv2.resize(v * known[..., None], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    w = cv2.resize(known.astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a = a if a.ndim == 3 else a[..., None]
    num, den = np.zeros_like(a), np.zeros_like(w)
    for s in (sigma * k * 0.35, sigma * k, sigma * k * 4):
        g = cv2.GaussianBlur(w, (0, 0), max(0.6, s))
        f = cv2.GaussianBlur(a, (0, 0), max(0.6, s))
        f = f if f.ndim == 3 else f[..., None]
        part = np.clip(1 - den, 0, 1) * np.minimum(1, g * 8)
        num += f / (g[..., None] + 1e-6) * part[..., None]
        den += part
    out = cv2.resize(num / (den[..., None] + 1e-6), (known.shape[1], known.shape[0]), interpolation=cv2.INTER_LINEAR)
    return out if out.ndim == 3 else out[..., None]


def tone(fill: np.ndarray, img: np.ndarray, known: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Match the light of a fill to the picture around the hole."""
    import cv2

    r = max(5, round(max(hole.shape) * 0.04)) | 1
    ring = known & (cv2.dilate(hole.astype(np.uint8), np.ones((r, r), np.uint8)) > 0) & ~hole
    if ring.sum() < 40:
        return fill
    d = np.clip(img.astype(np.float32) - fill, -40, 40)
    return fill + spread(d, ring.astype(np.float32), max(hole.shape) * 0.12)


def noise_level(img: np.ndarray, where: np.ndarray) -> float:
    import cv2

    g = gray(img).astype(np.float32)
    d = (g - cv2.GaussianBlur(g, (0, 0), 1.2))[where]
    return float(1.4826 * np.median(np.abs(d - np.median(d)))) if d.size > 60 else 0.0


def still(img: np.ndarray, hole: np.ndarray, progress: M.Progress = None, seed: int = 0) -> np.ndarray:
    """Filled picture, float BGR; only meaningful inside ``hole``."""
    h, w = hole.shape
    out = img.astype(np.float32).copy()
    todo = hole.copy()
    for b in sorted(groups(hole), key=lambda q: (q[2] - q[0]) * (q[3] - q[1])):
        x0, y0, x1, y1 = around(b, w, h, 2.4, 480)
        sub, hl = np.clip(out[y0:y1, x0:x1], 0, 255).astype(np.uint8), todo[y0:y1, x0:x1]
        if not hl.any():
            continue
        f = lama(sub, hl, progress).astype(np.float32)
        f = tone(f, sub, ~hl, hl)
        lack = noise_level(sub, ~hl) ** 2 - noise_level(np.clip(f, 0, 255).astype(np.uint8), hl) ** 2
        if lack > 0.2:
            g = np.random.default_rng(seed).normal(0, np.sqrt(lack) * 1.2, hl.shape).astype(np.float32)
            f += g[..., None]
        out[y0:y1, x0:x1][hl] = f[hl]
        todo[y0:y1, x0:x1] = False
    return out


# --------------------------------------------------------------------------- video


@dataclass
class Plan:
    """What the first pass learns about one frame."""

    pts: int
    hole: bytes | None  # PNG of the mask, None when there is nothing to remove
    to_ref: np.ndarray  # frame pixels -> reference pixels of its shot
    shot: int


def png(m: np.ndarray) -> bytes:
    import cv2

    return cv2.imencode(".png", m.astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


def unpng(b: bytes) -> np.ndarray:
    import cv2

    return np.asarray(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED))


def learn(src: Source, a: float, b: float | None, hole_at: Callable[[Any], np.ndarray | None], cut_times: list[float], step: Callable[[int], None]) -> list[Plan]:
    """Masks and camera motion of every frame, looking only at the background."""
    import cv2

    from ._vision_stab import corners, matched

    W, H = src.size
    sw, sh = src.fit(1280)
    up = np.diag([W / sw, H / sh, 1.0])
    dn = np.linalg.inv(up)
    cuts = Cuts(cut_times)
    out: list[Plan] = []
    prev: np.ndarray | None = None
    prev_ok: np.ndarray | None = None
    cur = np.eye(3)
    shot = -1
    for f in src.frames(a, b, "gray", (sw, sh)):
        m = hole_at(f)
        ok = np.full((sh, sw), 255, np.uint8)
        if m is not None:
            ok[cv2.dilate(cv2.resize(m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA), np.ones((9, 9), np.uint8)) > 0] = 0
        if cuts.push(f.t) or prev is None:
            cur = np.eye(3)
            shot += 1
        else:
            x, y = matched(prev, f.img, corners(prev, prev_ok))
            if len(y):
                keep = ok[np.clip(y[:, 1].astype(int), 0, sh - 1), np.clip(y[:, 0].astype(int), 0, sw - 1)] > 0
                x, y = x[keep], y[keep]
            t = None
            if len(x) >= 30:
                t, inl = cv2.findHomography(x, y, cv2.USAC_MAGSAC, 1.0, maxIters=3000, confidence=0.999)
                if t is not None and inl.sum() < 0.3 * len(x):
                    t = None
            if t is None and len(x) >= 6:
                q, _ = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                t = np.vstack([q, [0, 0, 1]]) if q is not None else None
            if t is not None:
                cur = cur @ np.linalg.inv(t)
                cur = cur / cur[2, 2]
        out.append(Plan(f.pts, png(m) if m is not None and m.any() else None, up @ cur @ dn, shot))
        prev, prev_ok = f.img, ok
        step(f.i)
    return out


class Plate:
    """The background of one shot in reference coordinates, only where it is needed."""

    def __init__(self, box: tuple[int, int, int, int]):
        self.x, self.y = box[0], box[1]
        w, h = box[2] - box[0], box[3] - box[1]
        self.rgb = np.zeros((h, w, 3), np.uint8)
        self.when = np.full((h, w), -1, np.int32)  # frame that a pixel came from
        self.t = np.array([[1, 0, -self.x], [0, 1, -self.y], [0, 0, 1.0]])

    def add(self, img: np.ndarray, usable: np.ndarray, to_ref: np.ndarray, i: int) -> None:
        import cv2

        h, w = self.when.shape
        m = self.t @ to_ref
        v = cv2.warpPerspective(usable.astype(np.uint8) * 255, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 250
        if v.any():
            v = cv2.erode(v.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            new = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            self.rgb[v] = new[v]
            self.when[v] = i

    def see(self, to_ref: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Plate and source frame numbers as the window ``box`` of a frame sees them."""
        import cv2

        m = self.t @ to_ref @ np.array([[1, 0, box[0]], [0, 1, box[1]], [0, 0, 1.0]])
        size = (box[2] - box[0], box[3] - box[1])
        c = cv2.warpPerspective(self.rgb, m, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        w = cv2.warpPerspective(self.when.astype(np.float32), m, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=-1)
        ok = cv2.warpPerspective((self.when >= 0).astype(np.uint8) * 255, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0) > 250
        ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # cubic sampling reaches one pixel further
        return c, np.where(ok, w, -1).astype(np.int32)


def clear_of(hole: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """Pixels far enough from the object to be free of its blur, edge colour and contact shadow."""
    import cv2

    if hole is None:
        return np.ones((h, w), bool)
    k = 2 * max(3, round(0.011 * w)) + 1
    return cv2.dilate(hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) == 0


def window(hole: np.ndarray) -> tuple[int, int, int, int]:
    """Even-aligned box around a hole with room for matching the surroundings."""
    h, w = hole.shape
    ys, xs = np.flatnonzero(hole.any(1)), np.flatnonzero(hole.any(0))
    p = max(24, round(0.25 * max(xs[-1] - xs[0], ys[-1] - ys[0])))
    return int(max(0, xs[0] - p)) // 2 * 2, int(max(0, ys[0] - p)) // 2 * 2, int(min(w // 2 * 2, (xs[-1] + p + 2) // 2 * 2)), int(min(h // 2 * 2, (ys[-1] + p + 2) // 2 * 2))


def plate_box(plans: list[Plan], limit: float, W: int, H: int) -> tuple[int, int, int, int]:
    import cv2

    pts = []
    for q in plans:
        if q.hole is None:
            continue
        b = window(unpng(q.hole) > 0)
        pts.append(cv2.perspectiveTransform(np.array([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]], np.float64), q.to_ref)[0])
    p = np.concatenate(pts)
    lo, hi = p.min(0), p.max(0)
    mid = np.median(p, 0)
    lo, hi = np.maximum(lo, mid - [limit * W, limit * H]), np.minimum(hi, mid + [limit * W, limit * H])
    return int(lo[0]) - 2, int(lo[1]) - 2, int(np.ceil(hi[0])) + 2, int(np.ceil(hi[1])) + 2


def settle(plate: np.ndarray, img: np.ndarray, ok: np.ndarray, hole: np.ndarray, flow: Flow) -> np.ndarray:
    """Move a plate onto the current picture (parallax, small errors) and match its light."""
    import cv2

    known = ok & ~hole
    if known.sum() > 400:
        base = img.copy()
        base[~known] = plate[~known]
        ga, gb = cv2.GaussianBlur(gray(base), (0, 0), 1.0), cv2.GaussianBlur(gray(plate), (0, 0), 1.0)
        f = np.clip(flow(ga, gb), -8, 8)
        f = spread(f, known.astype(np.float32), max(hole.shape) * 0.1)
        moved = warp(plate, f)
        e0 = np.abs(plate.astype(np.float32) - img)[known].mean()
        e1 = np.abs(moved.astype(np.float32) - img)[known].mean()
        if e1 < e0:
            plate = moved
    return tone(plate.astype(np.float32), img, known, hole)


def video(src: Source, a: float, b: float | None, plans: list[Plan], store: Any, tick: Callable[[float], None], progress: M.Progress = None) -> Iterator[tuple[Any, tuple[int, int, int, int] | None, np.ndarray | None, np.ndarray | None]]:
    """(frame planes, window, filled BGR window, hole in the window) for every frame; window None = frame untouched."""
    import cv2

    from ._vision_frames import to_bgr

    W, H = src.size
    at = {q.pts: i for i, q in enumerate(plans)}
    shots: dict[int, list[Plan]] = {}
    for q in plans:
        shots.setdefault(q.shot, []).append(q)
    boxes = {s: plate_box(v, 1.6, W, H) for s, v in shots.items() if any(q.hole for q in v)}
    n = len(plans)
    end = b if b is not None else src.duration + 1

    # second pass, backwards: what each hole will show later
    later: Plate | None = None
    shot = -1
    for f in src.backwards(a, end, "yuv", chunk=12):
        i = at.get(f.pts)
        if i is None:
            continue
        q = plans[i]
        if q.shot not in boxes:
            continue
        if q.shot != shot:
            later, shot = Plate(boxes[q.shot]), q.shot
        assert later is not None
        img = to_bgr(f.img, src)
        hole = unpng(q.hole) > 0 if q.hole else None
        if hole is not None:
            c, w = later.see(q.to_ref, window(hole))
            store.put(i, c, w)
        later.add(img, clear_of(hole, H, W), q.to_ref, i)
        tick(0.45 * (n - i) / n)
    del later

    # third pass, forwards: compose
    before: Plate | None = None
    made: Plate | None = None  # invented background, kept so that it stays the same in every frame
    shot = -1
    flow = Flow(fine=True)
    for f in src.frames(a, b, "yuv"):
        i = at.get(f.pts)
        if i is None or plans[i].shot not in boxes:
            yield f, None, None, None
            continue
        q = plans[i]
        if q.shot != shot:
            before, made, shot = Plate(boxes[q.shot]), Plate(boxes[q.shot]), q.shot
        assert before is not None and made is not None
        img = to_bgr(f.img, src)
        hole = unpng(q.hole) > 0 if q.hole else None
        if hole is None:
            yield f, None, None, None
        else:
            wn = window(hole)
            x0, y0, x1, y1 = wn
            cur, hl = img[y0:y1, x0:x1], hole[y0:y1, x0:x1]
            pa, wa = before.see(q.to_ref, wn)
            pb, wb = store.get(i)
            fill = cur.astype(np.float32)
            got = ~hl
            ka = np.where(wa >= 0, 1.0 / np.maximum(1, i - wa), 0.0) ** 3
            kb = np.where(wb >= 0, 1.0 / np.maximum(1, wb - i), 0.0) ** 3
            if (wa >= 0)[hl].any() or (wb >= 0)[hl].any():
                fa = settle(pa, cur, wa >= 0, hl, flow) if (wa >= 0)[hl].any() else None
                fb = settle(pb, cur, wb >= 0, hl, flow) if (wb >= 0)[hl].any() else None
                k = (ka / (ka + kb + 1e-12)).astype(np.float32)
                both = (wa >= 0) & (wb >= 0)
                k = np.where(both, cv2.GaussianBlur(k, (0, 0), 3), k)[..., None]
                mix = (fa if fb is None else fb if fa is None else fa * k + fb * (1 - k)) if fa is not None or fb is not None else fill
                real = ((wa >= 0) | (wb >= 0)) & hl
                assert mix is not None
                fill[real] = mix[real]
                got |= real
            rest = ~got
            if rest.sum() > 0:
                pm, wm = made.see(q.to_ref, wn)
                known = rest & (wm >= 0)
                if known.any():
                    t = tone(pm.astype(np.float32), np.clip(fill, 0, 255).astype(np.uint8), got & (wm >= 0) | ~hl & (wm >= 0), rest)
                    fill[known] = t[known]
                    # no visible seam between seen and invented background
                    k = smoothstep(cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 3), 0.0, 9.0)
                    near = got & hl & (wm >= 0) & (k < 1)
                    fill[near] = (fill * k[..., None] + t * (1 - k[..., None]))[near]
                    rest = rest & ~known
                if rest.sum() > 0.002 * hl.sum() + 6:
                    whole = img.copy()
                    whole[y0:y1, x0:x1] = np.clip(fill, 0, 255).astype(np.uint8)
                    miss = np.zeros((H, W), bool)
                    miss[y0:y1, x0:x1] = rest
                    new = np.clip(still(whole, miss, progress), 0, 255).astype(np.uint8)
                    fill[rest] = new[y0:y1, x0:x1][rest]
                    # remember it with its surroundings, so that later frames line up with it
                    area = cv2.dilate((miss | cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    keep = made.when.copy()
                    old = made.rgb.copy()
                    made.add(new, area, q.to_ref, i)
                    was = keep >= 0
                    made.rgb[was], made.when[was] = old[was], keep[was]
                elif rest.any():
                    s = spread(fill, got.astype(np.float32), 6)
                    fill[rest] = s[rest]
            yield f, wn, fill, hl
        before.add(img, clear_of(hole, H, W), q.to_ref, i)
        tick(0.45 + 0.55 * i / n)


class Store:
    """Second-pass results on disk, one small file per frame."""

    def __init__(self, folder: Any):
        self.dir = folder
        folder.mkdir(parents=True, exist_ok=True)

    def put(self, i: int, c: np.ndarray, w: np.ndarray) -> None:
        import cv2

        if (w >= 0).any():
            cv2.imwrite(str(self.dir / f"{i}.png"), c, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(self.dir / f"{i}.w.png"), (w + 1).clip(0, 65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        w = np.asarray(cv2.imread(str(self.dir / f"{i}.w.png"), cv2.IMREAD_UNCHANGED)).astype(np.int32) - 1
        f = self.dir / f"{i}.png"
        c = np.asarray(cv2.imread(str(f))) if f.exists() else np.zeros((*w.shape, 3), np.uint8)
        return c, w

    def clear(self) -> None:
        import shutil

        shutil.rmtree(self.dir, ignore_errors=True)


def soft_edge(hole: np.ndarray, px: float) -> np.ndarray:
    """1 inside the hole, falling to 0 within ``px`` outside it."""
    import cv2

    d = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 3)
    return 1 - smoothstep(d, 0.0, max(1.0, px))


__all__ = ["Plan", "Store", "lama", "learn", "png", "resize", "soft_edge", "still", "unpng", "video"]
