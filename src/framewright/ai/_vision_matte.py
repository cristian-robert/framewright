"""Alpha mattes: engines, edge refinement and temporal stability."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from . import _vision_models as M
from ._vision_apple import apple, coreml, session_id
from ._vision_util import Flow, gray, guided, resize, shrink, smoothstep, warp
from .models import ensure

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def vision_person(img: np.ndarray, sid: str = "", t: float = 0.0, quality: str = "accurate") -> np.ndarray:
    """``img`` BGRA; float mask at the picture's size."""
    m = apple().call("person", sid=sid, img=img, t=t, quality=quality)["mask"]
    return resize(m, img.shape[1], img.shape[0]).astype(np.float32) / 255


def vision_subject(img: np.ndarray, people: bool = False) -> np.ndarray:
    ms = apple().call("instances", img=img, people=people)["masks"]
    if not ms:
        return np.zeros(img.shape[:2], np.float32)
    return resize(np.max(np.stack(ms), 0).astype(np.float32), img.shape[1], img.shape[0])


def birefnet(img: np.ndarray, large: bool, progress: M.Progress = None) -> np.ndarray:
    """Matte of the main subject. The large model works at 2048 px and takes seconds per picture."""
    import cv2

    h, w = img.shape[:2]
    if large:
        m = coreml(M.birefnet_matting(progress), "gpu")
        x = cv2.resize(img, (2048, 2048), interpolation=cv2.INTER_AREA if w > 2048 else cv2.INTER_CUBIC)
        a = m.run(image=x)["alpha"][0, 0].astype(np.float32)
    else:
        m = coreml(ensure("birefnet-lite", progress), "gpu")
        x = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA if w > 1024 else cv2.INTER_CUBIC)
        x = ((x[..., 2::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        a = 1 / (1 + np.exp(-m.run(image=np.ascontiguousarray(x))["mask_logits"][0, 0].astype(np.float32)))
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC).clip(0, 1)


def snap(alpha: np.ndarray, img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Pull soft mask edges onto picture edges, only in the band where the mask is undecided."""
    import cv2

    if amount <= 0:
        return alpha
    h, w = alpha.shape
    r = max(2, round(max(w, h) / 260))
    g = img[..., :3].astype(np.float32) / 255
    band = cv2.blur((alpha > 0.5).astype(np.float32), (4 * r + 1, 4 * r + 1))
    band = ((band > 0.01) & (band < 0.99)) | ((alpha > 0.03) & (alpha < 0.97))
    if not band.any():
        return alpha
    q = guided(alpha, g, r, 2e-4, 2 if r >= 4 else 1)
    q = np.clip((q - 0.5) * 1.12 + 0.5, 0, 1)
    mix = cv2.blur(band.astype(np.float32), (r | 1, r | 1)) * amount
    return alpha + (q - alpha) * mix


def anchored(alpha: np.ndarray) -> np.ndarray:
    """Drop faint ghosts: soft alpha only counts near something solid."""
    import cv2

    k = min(1.0, 320 / max(alpha.shape))
    s = cv2.resize(alpha, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    core = cv2.morphologyEx((s > 0.8).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    reach = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))).astype(np.float32)
    keep = cv2.GaussianBlur(reach, (0, 0), 2.5)
    return alpha * resize(keep, alpha.shape[1], alpha.shape[0])


def crop_around(mask: np.ndarray, pad: float = 0.12) -> tuple[int, int, int, int] | None:
    """Pixel box around a mask with margins, or None when it covers nearly everything or nothing."""
    ys, xs = np.flatnonzero((mask > 0.3).any(1)), np.flatnonzero((mask > 0.3).any(0))
    h, w = mask.shape
    if not len(ys):
        return None
    m = pad * max(xs[-1] - xs[0], ys[-1] - ys[0]) + 8
    b = (int(max(0, xs[0] - m)), int(max(0, ys[0] - m)), int(min(w, xs[-1] + m)), int(min(h, ys[-1] + m)))
    return None if (b[2] - b[0]) * (b[3] - b[1]) > 0.85 * w * h else b


def agree(fine: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """Edges of ``fine`` where both masks see the same thing, ``coarse`` elsewhere."""
    import cv2

    r = max(5, round(max(fine.shape) * 0.02)) | 1
    d = np.abs(cv2.blur(fine, (r, r)) - cv2.blur(coarse, (r, r)))
    w = 1 - smoothstep(cv2.blur(d, (r, r)), 0.12, 0.3)
    return fine * w + coarse * (1 - w)


class Matter:
    """One matte per frame from the chosen engine."""

    def __init__(self, subject: str, quality: str, refine: float, still: bool, progress: M.Progress = None):
        self.subject, self.quality, self.refine, self.still, self.progress = subject, quality, refine, still, progress
        self.sid = "" if still else session_id("p")

    def reset(self) -> None:
        if self.sid:
            apple().call("person.end", sid=self.sid)

    def __call__(self, img: np.ndarray, t: float = 0.0) -> np.ndarray:
        person = self.subject == "person"
        a = vision_person(img, self.sid, t) if person else vision_subject(img)
        if self.quality == "best":
            if person and a.max() < 0.3:
                return a * 0
            b = crop_around(a) if not self.still or person else None
            if b:
                fine = np.zeros_like(a)
                fine[b[1] : b[3], b[0] : b[2]] = birefnet(img[b[1] : b[3], b[0] : b[2]], self.still, self.progress)
            else:
                fine = birefnet(img, self.still, self.progress)
            a = agree(fine, a) if person or (not self.still and a.max() > 0.3) else fine
        else:
            a = snap(a, img, self.refine)
        a = anchored(a)
        return smoothstep(a, 0.02, 0.98) * 0.35 + np.clip((a - 0.02) / 0.96, 0, 1) * 0.65


def steady(items: Iterator[tuple[Any, np.ndarray, np.ndarray, bool]], strength: float = 1.0) -> Iterator[tuple[Any, np.ndarray, float]]:
    """Remove flicker from mattes: each one is compared with its motion-compensated neighbours.

    Takes (key, picture, matte, starts a new shot) and yields (key, matte, flicker before filtering). Works one frame behind,
    without lag in the result.
    """
    flow = Flow()
    buf: list[tuple[Any, np.ndarray, np.ndarray]] = []
    linked: list[bool] = []  # linked[i]: buf[i] continues from buf[i-1]
    done: np.ndarray | None = None  # filtered matte of the frame before buf[-2]

    def settle(i: int) -> tuple[Any, np.ndarray, float]:
        nonlocal done
        key, g, a = buf[i]
        sides: list[np.ndarray] = []
        trust: list[np.ndarray] = []
        for j, ok in ((i - 1, linked[i]), (i + 1, i + 1 < len(buf) and linked[i + 1])):
            if not ok or not 0 <= j < len(buf):
                continue
            f = flow(g, buf[j][1])
            back = warp(buf[j][1], f)
            err = np.abs(back.astype(np.float32) - g.astype(np.float32))
            src = done if j < i and done is not None else buf[j][2]
            sides.append(warp(src, f))
            trust.append(resize(1 - smoothstep(err, 10, 32), a.shape[1], a.shape[0]))
        flick = float("nan")
        out = a
        if sides:
            edge = (a > 0.05) & (a < 0.95) | (sides[0] > 0.05) & (sides[0] < 0.95)
            flick = float(np.abs(a - sides[0])[edge].mean()) if edge.any() else 0.0
        if strength > 0 and sides:
            if len(sides) == 2:
                med = np.maximum(np.minimum(sides[0], sides[1]), np.minimum(np.maximum(sides[0], sides[1]), a))
                mean = (sides[0] + sides[1] + a) / 3
                goal, tr = med * 0.4 + mean * 0.2 + sides[0] * 0.4, np.minimum(trust[0], trust[1])
            else:
                goal, tr = (sides[0] + a) / 2, trust[0]
            out = a + (goal - a) * tr * strength
        done = out
        return key, out, flick

    for key, img, a, cut in items:
        buf.append((key, gray(shrink(img, 480)), a))
        linked.append(not cut and len(buf) > 1)
        if len(buf) >= 2:
            yield settle(len(buf) - 2)
        if len(buf) > 2:
            buf.pop(0)
            linked.pop(0)
    if buf:
        yield settle(len(buf) - 1)
