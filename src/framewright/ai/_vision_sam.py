"""SAM 2.1 video segmentation: click or box on one frame, follow the object both ways."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.errors import UserError
from . import _vision_models as M
from ._vision_apple import CoreML, coreml
from ._vision_io import Source
from ._vision_util import Cuts

N = 512
F16 = np.float16


class Sam:
    def __init__(self, progress: M.Progress = None):
        get: Callable[[str], CoreML] = lambda n: coreml(M.package(f"sam2.1-small/{n}", progress), "gpu")
        self.enc, self.dec, self.att, self.mem = get("vision_encoder"), get("mask_decoder"), get("memory_attention"), get("memory_encoder")
        self.pos = get("pointer_position")

    def encode(self, img: np.ndarray) -> dict[str, np.ndarray]:
        import cv2

        if img.shape[:2] != (N, N):
            img = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA if img.shape[1] > N else cv2.INTER_LINEAR)
        return self.enc.run(image=img)

    def decode(self, f: dict[str, np.ndarray], points: np.ndarray | None, features: np.ndarray | None = None) -> dict[str, np.ndarray]:
        rows = np.zeros((16, 3), F16)
        rows[:, 2] = -1
        if points is not None:
            rows[: len(points)] = points[:16]
        return self.dec.run(features_stride4=f["features_stride4"], features_stride8=f["features_stride8"], features=f["features_seed"] if features is None else features, points=rows)

    def remember(self, f: dict[str, np.ndarray], d: dict[str, np.ndarray], prompted: bool) -> np.ndarray:
        return self.mem.run(features_stride16=f["features_stride16"], field=d["field"], score=d["score"], prompted=np.array([float(prompted)], F16))["memory"]


def prompt_rows(points: list[list[float]] | None, box: list[float] | None) -> np.ndarray:
    rows: list[list[float]] = []
    if box:
        rows += [[box[0], box[1], 2], [box[2], box[3], 3]]
    for q in points or []:
        rows.append([float(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 1.0])
    if not rows:
        raise UserError("Say what to segment: points=[[x,y,1]], box=[x0,y0,x1,y1] or text", "Coordinates run from 0 to 1 across the frame at time t. Label 1 = on the object, 0 = not the object.")
    a = np.array(rows, np.float32)
    if a[:, :2].min() < -0.01 or a[:, :2].max() > 1.01:
        raise UserError("Points and boxes use 0..1 across the frame, not pixels", "Divide x by the width and y by the height.")
    a[:, :2] = a[:, :2].clip(0, 1)
    return a


class Memory:
    """Memories of one object: the prompted frame, the newest good frames and their object pointers."""

    def __init__(self, sam: Sam, index: int, mem: np.ndarray, ptr: np.ndarray):
        self.sam = sam
        self.first = (index, mem, ptr)
        self.recent: list[tuple[int, np.ndarray]] = []
        self.ptrs: list[tuple[int, np.ndarray]] = []

    def add(self, index: int, mem: np.ndarray, ptr: np.ndarray) -> None:
        self.recent = [(index, mem), *self.recent][:6]
        self.ptrs = [(index, ptr), *self.ptrs][:15]

    def attend(self, index: int, f: dict[str, np.ndarray]) -> np.ndarray:
        mems = [self.first[1]] + [m for _, m in self.recent]
        rows = [6] + list(range(len(self.recent)))
        while len(mems) < 7:
            mems.append(self.first[1])
            rows.append(6)
        ptrs = [(self.first[0], self.first[2]), *self.ptrs]
        while len(ptrs) < 16:
            ptrs.append(ptrs[0])
        dist = np.array([min(abs(index - i), 60) / 15 for i, _ in ptrs], F16)
        pos = self.sam.pos.run(distances=dist)["pointer_positions"]
        return self.sam.att.run(features_stride16=f["features_stride16"], memories=np.stack(mems).astype(F16), memory_rows=np.array(rows, np.int32), object_pointers=np.stack([q for _, q in ptrs]).astype(F16), pointer_positions=pos)["features"]


@dataclass
class ObjectMask:
    t: float
    pts: int
    score: float  # > 0: the object is visible
    iou: float  # the model's own estimate of mask quality
    data: bytes = b""

    @property
    def visible(self) -> bool:
        return self.score > 0 and self.iou > 0.3

    def logits(self) -> np.ndarray:
        """128 x 128 mask logits over the whole frame."""
        return np.frombuffer(zlib.decompress(self.data), np.int8).reshape(128, 128).astype(np.float32) / 8


@dataclass
class Tracked:
    masks: list[ObjectMask] = field(default_factory=list)  # in time order
    ref_t: float = 0.0
    cut_before: float | None = None
    cut_after: float | None = None


def _keep(f: Any, d: dict[str, np.ndarray]) -> ObjectMask:
    return ObjectMask(f.t, f.pts, float(d["score"][0]), float(d["iou"][0]), zlib.compress((d["field"].astype(np.float32) * 8).clip(-127, 127).astype(np.int8).tobytes(), 1))


def follow(src: Source, t: float, rows: np.ndarray, a: float, b: float | None, through_cuts: bool, cut_times: list[float], step: Callable[[int], None], progress: M.Progress = None) -> Tracked:
    """Masks of the prompted object for every frame between a and b (or the shot around t)."""
    sam = Sam(progress)
    size = (N, N)
    out = Tracked()
    n = 0

    def tick() -> None:
        nonlocal n
        n += 1
        step(n)

    mem: Memory | None = None
    cuts = Cuts(cut_times)
    seed: tuple[np.ndarray, np.ndarray] | None = None
    fwd: list[ObjectMask] = []
    for f in src.frames(max(a, t), b, "bgra", size):
        if cuts.push(f.t) and not through_cuts:
            out.cut_after = f.t
            break
        feats = sam.encode(f.img)
        if mem is None:
            d = sam.decode(feats, rows)
            if float((d["field"] > 0).mean()) < 1e-4:
                raise UserError("Nothing was found at that place", "Look at the frame at time t and give a box around the object, or several points on it.")
            out.ref_t = f.t
            m = sam.remember(feats, d, True)
            seed = (m, d["object_pointer"])
            mem = Memory(sam, f.i, m, d["object_pointer"])
        else:
            d = sam.decode(feats, None, mem.attend(f.i, feats))
            if float(d["score"][0]) > 0 and float(d["iou"][0]) > 0.5:
                mem.add(f.i, sam.remember(feats, d, False), d["object_pointer"])
        fwd.append(_keep(f, d))
        tick()
    back: list[ObjectMask] = []
    if out.ref_t > a + 0.5 / src.fps and seed:
        mem = Memory(sam, 0, *seed)
        cuts = Cuts(cut_times)
        i = 0
        cuts.push(out.ref_t)
        for f in src.backwards(a, out.ref_t, "bgra", size):
            if cuts.push(f.t) and not through_cuts:
                out.cut_before = back[-1].t if back else out.ref_t
                break
            i += 1
            feats = sam.encode(f.img)
            d = sam.decode(feats, None, mem.attend(i, feats))
            if float(d["score"][0]) > 0 and float(d["iou"][0]) > 0.5:
                mem.add(i, sam.remember(feats, d, False), d["object_pointer"])
            back.append(_keep(f, d))
            tick()
    out.masks = back[::-1] + fwd
    return out


def sharpen(sam: Sam, img: np.ndarray, m: ObjectMask) -> np.ndarray:
    """Alpha at picture size. Decodes again on a crop around the object, which gives several times finer edges."""
    import cv2

    from ._vision_matte import snap

    h, w = img.shape[:2]
    lo = m.logits()
    if not m.visible or not (lo > 0).any():
        return np.zeros((h, w), np.float32)
    ys, xs = np.flatnonzero((lo > 0).any(1)), np.flatnonzero((lo > 0).any(0))
    x0, x1, y0, y1 = xs[0] / 128 * w, (xs[-1] + 1) / 128 * w, ys[0] / 128 * h, (ys[-1] + 1) / 128 * h
    pad = 0.14 * max(x1 - x0, y1 - y0) + 12
    cx0, cy0, cx1, cy1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad))
    cw, ch = cx1 - cx0, cy1 - cy0
    field_ = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
    px = max(w, h) / 128  # one mask cell in pixels
    if cw * ch < 0.8 * w * h:
        crop = img[cy0:cy1, cx0:cx1]
        inside = (field_[cy0:cy1, cx0:cx1] > 0).astype(np.uint8)
        rows = [[(x0 - cx0) / cw, (y0 - cy0) / ch, 2.0], [(x1 - cx0) / cw, (y1 - cy0) / ch, 3.0]]
        # points deep inside the coarse mask keep the decoder on the same object
        d = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        for _ in range(3):
            y, x = np.unravel_index(int(d.argmax()), d.shape)
            r = float(d[y, x])
            if r < 2:
                break
            rows.append([x / cw, y / ch, 1.0])
            cv2.circle(d, (int(x), int(y)), int(max(r * 1.2, 8)), 0, -1)
        f = sam.encode(crop)
        got = sam.decode(f, np.array(rows, np.float32))
        fine = cv2.resize(got["field"].astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
        a, b = fine > 0, inside > 0
        if (a & b).sum() / max(1, (a | b).sum()) > 0.75:
            field_ = np.full((h, w), -16.0, np.float32)
            field_[cy0:cy1, cx0:cx1] = fine
            px = max(cw, ch) / 128
    # logits to a soft edge about one source pixel wide per few cells
    alpha = 1 / (1 + np.exp(-np.clip(field_ * 2.5, -30, 30)))
    if px > 1.5:
        alpha = snap(alpha, img)
    return alpha.astype(np.float32)
