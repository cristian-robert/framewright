"""Faces over time: detection with landmarks, identities that survive cuts, mouth activity."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.model import Asset
from ._vision_apple import apple, onnx
from ._vision_io import Source
from ._vision_models import ensure
from ._vision_util import Cuts, cuts_of, gray, iou, r3

# where eyes, nose and mouth corners sit in the 112 px crop the identity model expects
ANCHORS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
SAME = 0.40
FACES_V = 2  # version of the detect_faces sidecar
BEAT = 1 / 12  # lip pictures are compared over this many seconds, whatever the sampling rate


@dataclass
class Seen:
    t: float
    box: list[float]
    conf: float
    quality: float
    yaw: float
    pitch: float
    roll: float
    marks: dict[str, list[list[float]]]
    mouth: float = 0.0  # opening of the lips relative to the eye distance
    eyes: float = 0.0  # eye height / width, near 0 when closed
    lips: float | None = None  # how much the picture of the mouth changed, beyond the movement of the head


@dataclass
class Track:
    seen: list[Seen] = field(default_factory=list)
    vec: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (weight, embedding)
    id: str = ""
    least: int = 3  # samples needed to count as a face; fewer in very short shots
    patches: list[tuple[float, np.ndarray]] = field(default_factory=list)  # recent mouth pictures

    def watch_lips(self, g: np.ndarray) -> None:
        """Fill in ``lips`` of the newest sample. Outlines are poor in profile, pixels are not."""
        s = self.seen[-1]
        p = mouth_patch(g, s)
        if p is None:
            self.patches = []
            return
        old = [q for q in self.patches if 0.6 * BEAT <= s.t - q[0] <= 3.1 * BEAT]
        if old:
            t0, before = min(old, key=lambda q: abs(s.t - q[0] - BEAT))
            s.lips = lip_change(before, p) * (BEAT / (s.t - t0)) ** 0.5
        self.patches = [q for q in self.patches if s.t - q[0] < 3 * BEAT] + [(s.t, p)]

    def mean(self) -> np.ndarray | None:
        if not self.vec:
            return None
        v = sum(w * x for w, x in self.vec)
        return v / (np.linalg.norm(v) + 1e-9)


def _pts(m: dict[str, Any], k: str) -> np.ndarray:
    return np.array(m.get(k) or [], float).reshape(-1, 2)


def _opening(p: np.ndarray, axis: np.ndarray) -> float:
    """Extent of points at right angles to ``axis``."""
    if len(p) < 3:
        return 0.0
    n = np.array([-axis[1], axis[0]])
    d = p @ n
    return float(d.max() - d.min())


def look(img: np.ndarray, small: bool = False) -> list[dict[str, Any]]:
    """Faces in one BGRA picture, largest first."""
    kw: dict[str, Any] = {}
    if small:
        kw["tiles"] = [[0, 0, 1, 1]] + [[x, y, x + 0.4, y + 0.6] for y in (0, 0.4) for x in (0, 0.3, 0.6)]
    fs = apple().call("vision", img=img, do=["faces"], **kw)["faces"]
    return sorted(fs, key=lambda f: -(f["box"][2] - f["box"][0]))


def measure(f: dict[str, Any], t: float, w: int, h: int) -> Seen:
    m = f.get("marks") or {}
    k = np.array([w, h], float)
    le, re_ = _pts(m, "left_eye") * k, _pts(m, "right_eye") * k
    s = Seen(t, f["box"], f["conf"], f.get("quality", 0.0), f["yaw"], f["pitch"], f["roll"], m)
    if len(le) and len(re_):
        a, b = le.mean(0), re_.mean(0)
        size = max(np.linalg.norm(b - a), 0.35 * (f["box"][3] - f["box"][1]) * h)  # profiles have a short eye distance
        axis = np.array([np.cos(-f["roll"]), np.sin(-f["roll"])]) if np.linalg.norm(b - a) < 1 else (b - a) / np.linalg.norm(b - a)
        if axis[0] < 0:
            axis = -axis
        s.mouth = _opening(_pts(m, "inner_lips") * k, axis) / size
        across = np.array([axis[1], -axis[0]])
        s.eyes = float(np.mean([_opening(e, axis) / max(1e-6, _opening(e, across)) for e in (le, re_)]))
    return s


def mouth_patch(g: np.ndarray, s: Seen) -> np.ndarray | None:
    """Nose to chin at a fixed size, held by the nose, with even brightness."""
    import cv2

    h, w = g.shape
    nose = _pts(s.marks, "nose")
    size = (s.box[3] - s.box[1]) * h
    if not len(nose) or size < 24:
        return None
    c = nose.mean(0) * [w, h]
    k = 64 / (size * 0.9)
    m = np.array([[k, 0, 32 - k * c[0]], [0, k, 22 - k * c[1]]])
    p = cv2.warpAffine(g, m, (64, 64), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return (p - p.mean()) / (p.std() + 4)


def lip_change(a: np.ndarray, b: np.ndarray) -> float:
    """Change around the mouth between two patches, less the change of nose and cheeks."""
    import cv2

    (dx, dy), _ = cv2.phaseCorrelate(a[:32], b[:32], cv2.createHanningWindow((64, 32), cv2.CV_32F))
    move = np.array([[1, 0, np.clip(dx, -6, 6)], [0, 1, np.clip(dy, -6, 6)]])
    d = np.abs(b - cv2.warpAffine(a, move, (64, 64), borderMode=cv2.BORDER_REPLICATE))
    return max(0.0, float(d[30:58, 14:50].mean()) - 0.6 * float(d[4:26, 14:50].mean()))


def embed(img: np.ndarray, s: Seen, progress: Any = None) -> np.ndarray | None:
    """Identity vector of a face, or None when it cannot be lined up."""
    import cv2

    h, w = img.shape[:2]
    k = np.array([w, h], float)
    le, re_, no, li = (_pts(s.marks, n) * k for n in ("left_eye", "right_eye", "nose", "outer_lips"))
    if min(map(len, (le, re_, no, li))) == 0:
        return None
    eyes = sorted([le.mean(0), re_.mean(0)], key=lambda q: q[0])
    lips = li[np.argsort(li[:, 0])]
    crest = _pts(s.marks, "nose_crest") * k
    tip = crest[np.argmax(crest[:, 1])] if len(crest) else no.mean(0)
    src = np.array([eyes[0], eyes[1], tip, lips[0], lips[-1]], np.float32)
    m, _ = cv2.estimateAffinePartial2D(src, ANCHORS, method=cv2.LMEDS)
    if m is None:
        return None
    crop = cv2.warpAffine(img[..., :3], m, (112, 112), flags=cv2.INTER_AREA)
    net = onnx(ensure("sface", progress), keep=3)
    v = net.run(None, {net.get_inputs()[0].name: crop[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None]})[0].ravel()
    return v / (np.linalg.norm(v) + 1e-9)


def scan(src: Source, a: float, b: float | None, rate: float, small: bool, identify: bool, cut_times: list[float], step: Callable[[float], None], progress: Any = None) -> tuple[list[Track], list[float], list[float]]:
    """Follow every face; returns the people-tracks per shot, the sample times and the cuts."""
    live: list[Track] = []
    done: list[Track] = []
    times: list[float] = []
    cut_at: list[float] = []
    cuts = Cuts(cut_times)
    size = src.fit(1920)
    every = 0.0 if rate >= src.fps * 0.75 else 1 / rate
    gap = max(0.6, 2.5 * every)
    in_shot = 0

    def close() -> None:
        for tr in live:
            tr.least = min(3, in_shot)
        done.extend(live)
        live.clear()

    for f in src.frames(a, b, "bgra", size, every):
        if cuts.push(f.t):
            cut_at.append(next((c for c in reversed(cut_times) if c <= f.t + 2e-3), f.t))
            close()
            in_shot = 0
        in_shot += 1
        times.append(f.t)
        g = gray(f.img)
        now = [measure(q, f.t, *size) for q in look(f.img, small)]
        pairs = []
        for i, tr in enumerate(live):
            last = tr.seen[-1].box
            sz = max(last[2] - last[0], 1e-6)
            for j, s in enumerate(now):
                d = np.hypot((s.box[0] + s.box[2] - last[0] - last[2]) / 2, (s.box[1] + s.box[3] - last[1] - last[3]) / 2 * size[1] / size[0]) / sz
                ratio = (s.box[2] - s.box[0]) / sz
                if (iou(last, s.box) > 0.1 or d < 0.6 + 1.2 * (f.t - tr.seen[-1].t)) and 0.5 < ratio < 2:
                    pairs.append((d + abs(np.log(ratio)), i, j))
        used_i, used_j = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            live[i].seen.append(now[j])
        for j, s in enumerate(now):
            if j not in used_j:
                live.append(Track([s]))
        done += [tr for tr in live if f.t - tr.seen[-1].t > gap]
        live[:] = [tr for tr in live if f.t - tr.seen[-1].t <= gap]
        for tr in live:
            if tr.seen[-1].t == f.t:
                tr.watch_lips(g)
        if identify:
            for tr in live:
                s = tr.seen[-1]
                if s.t != f.t:
                    continue
                px = (s.box[2] - s.box[0]) * size[0]
                w = max(0.05, np.cos(s.yaw)) * min(1.0, px / 90) * (0.3 + s.quality)
                if len(tr.vec) < 4 or w > 1.15 * min(q[0] for q in tr.vec):
                    if len(tr.vec) and len(tr.seen) % 5 and len(tr.vec) < 4:
                        continue
                    v = embed(f.img, s, progress)
                    if v is not None:
                        tr.vec = sorted([*tr.vec, (w, v)], key=lambda q: -q[0])[:4]
        step(f.t)
    close()
    return [t for t in done if len(t.seen) >= (t.least if every < 0.2 else 1)], times, cut_at


def name_people(tracks: list[Track]) -> None:
    """Give tracks of the same person the same id. People who are on screen together stay apart."""
    tracks.sort(key=lambda t: t.seen[0].t)
    groups = [[t] for t in tracks]

    def clash(a: list[Track], b: list[Track]) -> bool:
        return any(x.seen[0].t <= y.seen[-1].t and y.seen[0].t <= x.seen[-1].t for x in a for y in b)

    def like(a: list[Track], b: list[Track]) -> float:
        s = [float(u @ v) for x in a for y in b if (u := x.mean()) is not None and (v := y.mean()) is not None]
        return float(np.mean(s)) if s else -1.0

    while len(groups) > 1:
        best = max(((like(a, b), i, j) for i, a in enumerate(groups) for j, b in enumerate(groups) if i < j and not clash(a, b)), default=(-1.0, 0, 0))
        if best[0] < SAME:
            break
        groups[best[1]] += groups.pop(best[2])
    groups.sort(key=lambda g: -sum((s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) for t in g for s in t.seen))
    for i, g in enumerate(groups):
        for t in g:
            t.id = f"face{i + 1}"


def activity(seen: list[Seen], window: float = 0.5) -> np.ndarray:
    """How much the mouth is moving around each sample."""
    t = np.array([s.t for s in seen])
    m = np.array([s.mouth for s in seen])
    if len(t) < 3:
        return np.zeros(len(t))
    out = np.zeros(len(t))
    for i in range(len(t)):
        k = np.abs(t - t[i]) <= window / 2 + 1e-6
        out[i] = m[k].std() + 0.5 * np.abs(np.diff(m[k])).mean() if k.sum() > 2 else 0.0
    return out


def people(tracks: list[Track]) -> dict[str, list[Track]]:
    out: dict[str, list[Track]] = {}
    for t in sorted(tracks, key=lambda t: (int(t.id[4:] or 0), t.seen[0].t)):
        out.setdefault(t.id, []).append(t)
    return out


def motion_track(name: str, parts: list[Track], src: Source, smooth: float = 0.12) -> dict[str, Any]:
    """One entry per frame while the face is visible; between appearances the value is held, not blended."""
    from ._vision_util import gauss

    ts: list[float] = []
    rows: list[np.ndarray] = []
    for p in parts:
        t = np.array([s.t for s in p.seen])
        v = np.array([[(s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2, s.box[2] - s.box[0], s.box[3] - s.box[1], -np.degrees(s.roll)] for s in p.seen])
        n = max(1, round((t[-1] - t[0]) * src.fps) + 1)
        g = t[0] + np.arange(n) / src.fps
        full = gauss(np.stack([np.interp(g, t, v[:, k]) for k in range(5)], 1), smooth * src.fps)
        if ts and g[0] - ts[-1] > 1.5 / src.fps:
            ts.append(float(g[0]) - 0.5 / src.fps)
            rows.append(rows[-1])
        ts += g.tolist()
        rows += list(full)
    a = np.array(rows)
    return {"name": name, "kind": "face", "ref_t": round(ts[0], 4), "t": r3(ts), "x": r3(a[:, 0]), "y": r3(a[:, 1]), "w": r3(a[:, 2]), "h": r3(a[:, 3]), "scale": r3(a[:, 3] / a[0, 3]), "rotation": r3(a[:, 4])}


def dump(who: dict[str, list[Track]], times: list[float], cuts: list[float], rate: float) -> dict[str, Any]:
    faces = []
    for fid, parts in who.items():
        samples = []
        for p in parts:
            for s, act in zip(p.seen, activity(p.seen)):
                samples.append({"t": s.t, "box": s.box, "conf": s.conf, "yaw": s.yaw, "pitch": s.pitch, "roll": s.roll, "mouth": s.mouth, "talk": float(act), "lips_move": s.lips, "eyes_open": s.eyes, "quality": s.quality,
                                "eyes": [np.mean(q, 0).tolist() for q in (s.marks.get("left_eye"), s.marks.get("right_eye")) if q], "nose": np.mean(s.marks["nose"], 0).tolist() if s.marks.get("nose") else None, "lips": np.mean(s.marks["outer_lips"], 0).tolist() if s.marks.get("outer_lips") else None})  # fmt: skip
        faces.append({"id": fid, "segments": [[p.seen[0].t, p.seen[-1].t + 1 / rate] for p in parts], "samples": samples})
    return r3({"v": FACES_V, "faces": faces, "times": times, "cuts": cuts, "rate": rate})


def scanned(job: Any, asset: Asset, step: Callable[[float], None], rate: float = 12.0) -> dict[str, Any]:
    """The detect_faces sidecar, from an earlier run or made now."""
    got = job.analysis.get("detect_faces")
    if isinstance(got, dict) and got.get("v") == FACES_V and "times" in got and got.get("whole", True) and got.get("rate", 0) >= rate * 0.6:
        return got
    src = Source(asset)
    tr, times, cuts = scan(src, 0.0, None, rate, False, True, cuts_of(job, asset), step)
    name_people(tr)
    return dump(people(tr), times, cuts, min(rate, src.fps))
