"""What is in the picture: subject, faces, skin, sky, depth, and every kind of selection.

The media tools (ai.registry) answer when they are installed; classical methods step in otherwise and say so.
Masks are float [h, w], 0..1, white = selected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..core.paths import cache_dir
from .base import Pic, bgr8, gauss, luma, oklab, scale_to, smooth


@dataclass
class Answer:
    data: dict[str, Any]
    assets: list[Any]
    sidecar: Any = None

    def files(self, *roles: str) -> list[str]:
        return [a.path for a in self.assets if a.role in roles]


class Missing(UserError):
    """The tool is not there or could not run; the caller may have another way."""


def snapshot(p: Pic, side: int | None = None) -> Path:
    """The present pixels as a PNG for a tool. Named by content, so tools can cache."""
    a = p.a
    if side and max(p.w, p.h) > side:
        f = side / max(p.w, p.h)
        a = scale_to(a, round(p.w * f), round(p.h * f))
    u = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    u = u[..., [2, 1, 0, 3]] if u[..., 3].min() < 255 else u[..., 2::-1]
    u = np.ascontiguousarray(u)
    f2 = cache_dir("photo") / f"{hashlib.sha1(u.tobytes() + str(u.shape).encode()).hexdigest()[:20]}.png"
    if not f2.exists():
        tmp = f2.with_suffix(".tmp.png")
        cv2.imwrite(str(tmp), u, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        tmp.replace(f2)
        old = sorted(cache_dir("photo").glob("*.png"), key=lambda q: q.stat().st_mtime)
        for q in old[:-60]:
            q.unlink(missing_ok=True)
    return f2


def ask(p: Pic, tool: str, params: dict[str, Any], side: int | None = None, files: tuple[str, ...] = ()) -> Answer:
    """Run a media tool on the picture. Raises Missing when it is not available, UserError when it found nothing."""
    from ..ai import registry as reg
    from ..media.probe import probe
    from ..media.shown import bare

    try:
        t = reg.tools().get(tool)
    except Exception as e:  # a tool module that fails to import must not take the photo steps down
        raise Missing(f"The media tools could not be loaded: {e}") from None
    if t is None:
        raise Missing(f"The media tool {tool!r} is not installed")
    known = {k: v for k, v in params.items() if k in t.params}
    full = reg.check_params(t, known)
    src = snapshot(p, side)
    stamps = [Path(f).stat().st_mtime_ns if Path(f).exists() else 0 for f in files]
    key = hashlib.sha1(json.dumps(["photo", tool, 1, full, src.name, stamps], sort_keys=True, default=str).encode()).hexdigest()[:24]
    out = cache_dir("tools") / key
    meta = out / "photo.json"
    if meta.exists():
        d = json.loads(meta.read_text())
        assets = [reg.NewAsset(**a) for a in d["assets"]]
        if all(Path(a.path).exists() for a in assets):
            return Answer(d["data"], assets, d["sidecar"])
    try:
        res = t.fn(reg.Job(out=out), bare(probe(src), "the picture as it is now, its private places are already painted over"), full)
    except UserError as e:
        text = str(e)
        if any(w in text.lower() for w in ("not built", "download", "needs onnx", "needs the tokenizers", "disk space", "helper", "model", "install")):
            raise Missing(text) from None
        raise
    except Exception as e:
        raise Missing(f"{tool} failed: {type(e).__name__}: {e}") from None
    out.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"data": res.data, "assets": [vars(a) for a in res.assets], "sidecar": res.sidecar}, default=_plain))
    return Answer(res.data, res.assets, res.sidecar)


def _plain(o: Any) -> Any:
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def read_gray(path: str, w: int, h: int, raw: bool = False) -> np.ndarray:
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise UserError(f"Cannot read the mask {path}")
    top = 65535.0 if im.dtype == np.uint16 else 255.0 if im.dtype == np.uint8 else 1.0
    a = im.astype(np.float32) / top
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 and a[..., 3].min() < 0.999 else a[..., :3].mean(-1)
    if (a.shape[1], a.shape[0]) != (w, h):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if a.shape[1] > w else cv2.INTER_LINEAR if raw else cv2.INTER_CUBIC)
    return np.clip(a, 0, 1)


# --------------------------------------------------------------------------- edge-aware refinement


def refine(m: np.ndarray, guide: np.ndarray, radius: float, eps: float = 1e-4, side: int = 1024) -> np.ndarray:
    """Pull the edges of a mask onto the edges of the picture (colour guided filter, solved small and applied at full size)."""
    h, w = guide.shape[:2]
    f = min(1.0, side / max(w, h))
    sw, sh = max(4, round(w * f)), max(4, round(h * f))
    g = np.clip(cv2.resize(guide[..., :3], (sw, sh), interpolation=cv2.INTER_AREA), 0, 1)
    q = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    r = max(1, round(radius * f))
    box = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mg, mq = box(g), box(q)
    cov = box(g * q[..., None]) - mg * mq[..., None]
    s = np.empty((sh, sw, 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            s[..., i, j] = s[..., j, i] = box(g[..., i] * g[..., j]) - mg[..., i] * mg[..., j]
        s[..., i, i] += eps
    a = np.linalg.solve(s, cov[..., None])[..., 0].astype(np.float32)
    b = mq - (a * mg).sum(-1)
    a, b = box(a), box(b)
    up = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip((up(a) * guide[..., :3]).sum(-1) + up(b), 0, 1)


# --------------------------------------------------------------------------- subject


def subject(p: Pic, quality: str = "fast", kind: str = "auto") -> tuple[np.ndarray, str]:
    """Matte of the main subject and how it was found."""
    key = ("subject", quality, kind)
    if key in p.memo:
        return p.memo[key]
    al = p.a[..., 3]
    if al.min() < 0.5 and 0.02 < float((al > 0.5).mean()) < 0.97:
        got = (al.copy(), "its own transparency")
    else:
        how = ""
        try:
            tries = [kind] if kind != "auto" else ["auto", "person"]
            m: np.ndarray | None = None
            for s in tries:
                try:
                    ans = ask(p, "remove_background", {"subject": s, "quality": quality}, 4096)
                    m = read_gray(ans.files("matte")[0], p.w, p.h)
                    break
                except Missing:
                    raise
                except UserError:
                    continue
            if m is None:
                raise UserError("No clear subject stands out in this picture", 'Point at it instead: mask {"type": "object", "point": [x, y]} or a box')
            how = "the matting model"
        except Missing as e:
            m = _grabcut(p)
            how = f"GrabCut, a rough fallback ({e.message})"
        got = (m, how)
    p.memo[key] = got
    return got


def saliency(rgb: np.ndarray) -> np.ndarray:
    """What stands out: colour distance to the border, contrast against the surroundings, and a centre prior. Small float map."""
    f = 256 / max(rgb.shape[:2])
    s = cv2.resize(rgb, (max(8, round(rgb.shape[1] * f)), max(8, round(rgb.shape[0] * f))), interpolation=cv2.INTER_AREA)
    lab = oklab(np.clip(s, 0, 1)) * [1, 2.2, 2.2]
    h, w = lab.shape[:2]
    e = max(2, min(h, w) // 16)
    edge = np.concatenate([lab[:e].reshape(-1, 3), lab[-e:].reshape(-1, 3), lab[:, :e].reshape(-1, 3), lab[:, -e:].reshape(-1, 3)])
    c = np.cov(edge.T) + np.eye(3) * 2e-3
    d = lab - edge.mean(0)
    maha = np.sqrt(np.einsum("...i,ij,...j", d, np.linalg.inv(c), d))
    dog = np.linalg.norm(cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 2) - cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 28), axis=-1)
    y, x = np.mgrid[0:h, 0:w]
    ctr = np.exp(-(((x / w - 0.5) / 0.36) ** 2 + ((y / h - 0.52) / 0.42) ** 2) / 2)
    m = (maha / (maha.max() + 1e-6) + dog / (dog.max() + 1e-6)) * (0.35 + ctr)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
    return (m - m.min()) / (np.ptp(m) + 1e-6)


def _grabcut(p: Pic, box: tuple[int, int, int, int] | None = None, point: np.ndarray | None = None) -> np.ndarray:
    a = p.small(480)
    h, w = a.shape[:2]
    f = w / p.w
    im = bgr8(a)
    mk = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    if box:
        x0, y0, x1, y1 = (round(v * f) for v in box)
        mk[:] = cv2.GC_BGD
        mk[y0:y1, x0:x1] = cv2.GC_PR_FGD
    else:
        s = cv2.resize(saliency(a), (w, h))
        if point is not None:
            y, x = np.mgrid[0:h, 0:w]
            q = point * f
            s = np.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2) / (2 * (0.16 * min(w, h)) ** 2))
        t = np.quantile(s, 0.72)
        mk[s > t] = cv2.GC_PR_FGD
        mk[s > np.quantile(s, 0.93)] = cv2.GC_FGD
        e = max(1, min(w, h) // 60)
        if point is None:
            mk[:e], mk[:, :e], mk[:, -e:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    b, g = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(1)
    try:
        cv2.grabCut(im, mk, (0, 0, 1, 1), b, g, 6, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        raise UserError("No clear subject stands out in this picture", "Give a box around it") from None
    m = np.isin(mk, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < big * 0.12:
                m[lb == i] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if m.mean() < 0.005:
        raise UserError("No clear subject stands out in this picture", "Give a box around it")
    big_m = cv2.resize(m.astype(np.float32), (p.w, p.h), interpolation=cv2.INTER_LINEAR)
    r = refine(big_m, p.a, max(p.w, p.h) * 0.006, 2e-5)
    return smooth(r, 0.15, 0.85)


def thing(p: Pic, box: Any = None, points: Any = None) -> tuple[np.ndarray, str]:
    """One object, pointed at with a box or points."""
    key = ("thing", json.dumps([box, points], default=str))
    if key in p.memo:
        return p.memo[key]
    q = p.points(points) if points is not None else None
    b = p.box(box) if box is not None else None
    if q is None and b is None:
        raise UserError("An object selection needs a 'point' or a 'box'")
    par: dict[str, Any] = {}
    if b:
        par["box"] = [b[0] / p.w, b[1] / p.h, b[2] / p.w, b[3] / p.h]
    if q is not None:
        label = [int(v[2]) if len(v) > 2 else 1 for v in points or []]  # a third value 0 marks what is not the object
        par["points"] = [[float(x / p.w), float(y / p.h), k] for (x, y), k in zip(q, label)]
    try:
        ans = ask(p, "segment_object", par, 4096)
        got = (read_gray(ans.files("matte")[0], p.w, p.h), "the segmentation model")
    except Missing as e:
        got = (_grabcut(p, b, q.mean(0) if q is not None else None), f"GrabCut, a rough fallback ({e.message})")
    p.memo[key] = got
    return got


# --------------------------------------------------------------------------- faces


@dataclass
class Face:
    box: tuple[float, float, float, float]  # px
    eyes: list[tuple[float, float]] = field(default_factory=list)  # left in the picture first
    mouth: tuple[float, float] | None = None
    parts: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # outlines in px: left_eye, right_eye, inner_lips, outer_lips...
    score: float = 1.0
    yaw: float = 0.0  # radians, 0 = looks into the camera

    @property
    def size(self) -> float:
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


def faces(p: Pic, need: bool = False) -> tuple[list[Face], str]:
    """Faces, largest first."""
    if "faces" not in p.memo:
        try:
            ans = ask(p, "detect_faces", {}, 2560)
            p.memo["faces"] = (_faces_from(p, ans), "the face model")
        except Missing as e:
            p.memo["faces"] = (_vision(p), f"Apple's basic face detector ({e.message})")
        except UserError:
            p.memo["faces"] = ([], "the face model")
    fs, how = p.memo["faces"]
    if need and not fs:
        raise UserError("No face found in this picture", "Use a mask or a box instead")
    return fs, how


def _faces_from(p: Pic, ans: Answer) -> list[Face]:
    raw = ans.data.get("faces")
    if not raw or not isinstance(raw, list) or not isinstance(raw[0], dict):
        sc = ans.sidecar if isinstance(ans.sidecar, dict) else {}
        raw = sc.get("faces") or raw or []
        if not raw and sc.get("frames"):
            raw = sc["frames"][0].get("faces", [])
    full = {}
    if isinstance(ans.sidecar, dict):
        full = {i: f for i, f in enumerate(ans.sidecar.get("faces") or []) if isinstance(f, dict)}
    out = []
    for i, f in enumerate(raw or []):
        f = {**full.get(i, {}), **f}
        b = [float(v) for v in f.get("box", ())]
        if len(b) != 4:
            continue
        if max(b) <= 1.5:
            b = [b[0] * p.w, b[1] * p.h, b[2] * p.w, b[3] * p.h]
        lm = f.get("landmarks") or f.get("parts") or {}
        parts: dict[str, list[tuple[float, float]]] = {}
        if isinstance(lm, dict):
            for n, pts in lm.items():
                arr = np.array(pts, float).reshape(-1, 2) if pts else np.zeros((0, 2))
                if len(arr) and np.abs(arr).max() <= 1.5:
                    arr = arr * [p.w, p.h]
                parts[n] = [(float(x), float(y)) for x, y in arr]
        eyes = None
        if f.get("eyes"):
            e = np.array(f["eyes"], float).reshape(-1, 2)
            eyes = e * [p.w, p.h] if np.abs(e).max() <= 1.5 else e
        one = _face(b, parts, float(f.get("score", f.get("confidence", 1.0))), eyes)
        one.yaw = float(f.get("yaw") or 0.0)
        out.append(one)
    return sorted(out, key=lambda f: -f.size)


def _vision(p: Pic) -> list[Face]:
    """Apple's face detector through pyobjc, when that is installed."""
    try:
        import Foundation
        import Vision
    except ImportError:
        return []
    ok, buf = cv2.imencode(".png", bgr8(p.small(1600)))
    if not ok:
        return []
    raw = buf.tobytes()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(Foundation.NSData.dataWithBytes_length_(raw, len(raw)), None)
    req = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    if not h.performRequests_error_([req], None)[0]:
        return []
    out = []
    names = {"left_eye": "leftEye", "right_eye": "rightEye", "left_eyebrow": "leftEyebrow", "right_eyebrow": "rightEyebrow", "outer_lips": "outerLips", "inner_lips": "innerLips", "nose": "nose", "contour": "faceContour"}
    for o in req.results() or []:
        b = o.boundingBox()
        x, y, w, hh = b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height
        parts: dict[str, list[tuple[float, float]]] = {}
        lm = o.landmarks()
        for n, attr in names.items():
            reg = getattr(lm, attr)() if lm else None
            if reg is not None and reg.pointCount():
                q = reg.normalizedPoints()
                parts[n] = [((x + q[i].x * w) * p.w, (y + (1 - q[i].y) * hh) * p.h) for i in range(reg.pointCount())]
        out.append(_face((x * p.w, y * p.h, (x + w) * p.w, (y + hh) * p.h), parts, float(o.confidence())))
    return sorted(out, key=lambda f: -f.size)


def _face(box: Any, parts: dict[str, list[tuple[float, float]]], score: float, eyes: Any = None) -> Face:
    e = [tuple(np.mean(parts.get(n.replace("eye", "pupil")) or parts[n], 0)) for n in ("left_eye", "right_eye") if parts.get(n)] or [tuple(v) for v in (eyes if eyes is not None else [])]
    lips = parts.get("outer_lips") or parts.get("mouth") or parts.get("lips")
    m = tuple(float(v) for v in np.mean(lips, 0)) if lips else None
    x0, y0, x1, y1 = (float(v) for v in box)
    return Face((x0, y0, x1, y1), sorted((float(x), float(y)) for x, y in e), (m[0], m[1]) if m else None, parts, score)


def ellipse(p: Pic, cx: float, cy: float, rx: float, ry: float, soft: float = 0.35, rot: float = 0.0) -> np.ndarray:
    """Soft ellipse; ``soft`` is the share of the radius that fades."""
    y, x = np.ogrid[0 : p.h, 0 : p.w]
    dx, dy = x + 0.5 - cx, y + 0.5 - cy
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    d = np.sqrt(((dx * c + dy * s) / max(rx, 0.5)) ** 2 + ((-dx * s + dy * c) / max(ry, 0.5)) ** 2)
    return (1 - smooth(d, 1 - soft, 1 + 1e-3)).astype(np.float32)


def face_mask(p: Pic) -> tuple[np.ndarray, str]:
    fs, how = faces(p, need=True)
    m = np.zeros((p.h, p.w), np.float32)
    for f in fs:
        x0, y0, x1, y1 = f.box
        m = np.maximum(m, ellipse(p, (x0 + x1) / 2, (y0 + y1) / 2 - (y1 - y0) * 0.04, (x1 - x0) * 0.6, (y1 - y0) * 0.68, 0.3))
    return m, f"{len(fs)} face{'s' * (len(fs) != 1)} from {how}"


PARTS = ("skin", "neck", "ears", "eyes", "brows", "lips", "mouth", "teeth", "hair", "glasses")


def face_parts(p: Pic) -> dict[str, np.ndarray]:
    """Mattes by part from the face parsing model; empty when it is not there."""
    if "parts" not in p.memo:
        out: dict[str, np.ndarray] = {}
        try:
            from ..ai import registry as reg

            t = reg.tools().get("face_parts")
            text = t.params["parts"].get("desc", "") if t else ""
            ans = ask(p, "face_parts", {"parts": [q for q in PARTS if q in text], "faces": 8}, 4096)
            out = {Path(f).stem: read_gray(f, p.w, p.h) for f in ans.files("matte")}
        except UserError:  # no model, or no face
            pass
        p.memo["parts"] = out
    return p.memo["parts"]


def skin(p: Pic) -> tuple[np.ndarray, str]:
    """Skin by colour, tuned to the faces in the picture when there are any."""
    if "skin" in p.memo:
        return p.memo["skin"]
    f = min(1.0, 1400 / max(p.w, p.h))
    s = cv2.resize(np.clip(p.a[..., :3], 0, 1), (round(p.w * f), round(p.h * f)), interpolation=cv2.INTER_AREA) if f < 1 else np.clip(p.a[..., :3], 0, 1)
    lab = cv2.GaussianBlur(oklab(s), (0, 0), max(0.6, max(s.shape[:2]) / 900))
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    c = np.hypot(lab[..., 1], lab[..., 2])
    base = smooth(hue, 8, 28) * (1 - smooth(hue, 74, 96)) * smooth(c, 0.012, 0.035) * (1 - smooth(c, 0.16, 0.22)) * smooth(lab[..., 0], 0.18, 0.32)
    how = "skin colours"
    fs, _ = faces(p)
    if fs:
        near = np.zeros(lab.shape[:2], np.float32)
        tuned = np.zeros(lab.shape[:2], np.float32)
        yy, xx = np.mgrid[0 : lab.shape[0], 0 : lab.shape[1]]
        for q in fs[:12]:
            x0, y0, x1, y1 = (v * f for v in q.box)
            w, h = x1 - x0, y1 - y0
            core = lab[int(max(0, y0 + h * 0.45)) : int(y0 + h * 0.75), int(max(0, x0 + w * 0.2)) : int(x0 + w * 0.8)].reshape(-1, 3)
            if len(core) < 12:
                continue
            med = np.median(core, 0)
            d = np.sqrt(((lab[..., 0] - med[0]) / 0.42) ** 2 + ((lab[..., 1] - med[1]) / 0.034) ** 2 + ((lab[..., 2] - med[2]) / 0.034) ** 2)
            reach = np.exp(-((((xx - (x0 + x1) / 2) / (w * 1.5)) ** 2 + ((yy - (y0 + y1) / 2 - h * 0.35) / (h * 1.6)) ** 2) ** 2))
            tuned = np.maximum(tuned, (1 - smooth(d, 0.95, 1.75)) * reach)
            near = np.maximum(near, reach)
        try:  # hands and arms belong to the people in the picture, bricks and wood do not
            who, by = subject(p, kind="person")
            who = cv2.resize(who, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_AREA) if "GrabCut" not in by else 0 * near
        except UserError:
            who = 0 * near
        base = np.maximum(tuned * np.maximum(who, 0.0 if np.any(who) else 1.0), base * who)
        how = "the faces' own skin colour"
    m = cv2.resize(base.astype(np.float32), (p.w, p.h), interpolation=cv2.INTER_LINEAR)
    m = refine(gauss(m, max(p.w, p.h) * 0.0016), p.a, max(p.w, p.h) * 0.006, 4e-4)
    m = smooth(m, 0.2, 0.75)
    got = p.memo["skin"] = (m, how)
    return got


# --------------------------------------------------------------------------- sky and depth


NO_SKY = "No sky found"


def sky_like(a: np.ndarray, colour_only: bool = False) -> np.ndarray:
    """How much each pixel of a small picture looks like a smooth sky: blue, pale, or warm near the top. colour_only forgets about smooth."""
    lab = oklab(a)
    c = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    y = luma(a)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    rough = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.5)
    blue = smooth(hue, 195, 225) * (1 - smooth(hue, 285, 305)) * smooth(c, 0.012, 0.035)
    pale = (1 - smooth(c, 0.03, 0.06)) * smooth(lab[..., 0], 0.62, 0.8)
    warm = (1 - smooth(np.abs((hue - 60 + 180) % 360 - 180), 40, 62)) * smooth(lab[..., 0], 0.62, 0.78) * smooth(np.linspace(1, 0, a.shape[0])[:, None], 0.3, 0.6)
    like = np.maximum(np.maximum(blue, pale), warm * 0.9)
    return like if colour_only else like * (1 - smooth(rough, 0.10, 0.28))


def sky(p: Pic) -> tuple[np.ndarray, str]:
    if "sky" in p.memo:
        return p.memo["sky"]
    try:
        ans = ask(p, "segment_sky", {}, 2560)
        got = p.memo["sky"] = (read_gray(ans.files("matte")[0], p.w, p.h), "the sky model")
        return got
    except Missing:
        pass
    try:
        from .sky import find

        k = find(p)
        got = p.memo["sky"] = (k.alpha, k.sure)
        return got
    except UserError as e:
        if NO_SKY in e.message:
            raise
    a = p.small(512)
    h, w = a.shape[:2]
    lab = oklab(a)
    like = sky_like(a)
    n, lb, st, _ = cv2.connectedComponentsWithStats((like > 0.42).astype(np.uint8), connectivity=4)
    keep = np.zeros((h, w), np.float32)
    top = set(np.unique(lb[: max(2, h // 40)])) - {0}
    for i in top:
        if st[i, cv2.CC_STAT_AREA] > h * w * 0.004:
            keep[lb == i] = 1
    if keep.mean() < 0.008:
        raise UserError("No sky found in this picture", "Use a linear or a colour mask instead")
    # what lies between the found parts and matches their colour, such as sky seen through branches
    ref = lab[keep > 0]
    med, sd = np.median(ref, 0), ref.std(0) + [0.03, 0.012, 0.012]
    d = np.sqrt((((lab - med) / sd) ** 2).sum(-1))
    low = int(np.nonzero(keep.any(1))[0].max())
    row = 1 - smooth(np.arange(h), low * 1.0, low * 1.1 + 2)[:, None]
    m = np.maximum(keep, (1 - smooth(d, 1.6, 3.2)) * row * smooth(like, 0.1, 0.4))
    big = refine(cv2.resize(m.astype(np.float32), (p.w, p.h)), p.a, max(p.w, p.h) * 0.008, 1e-4)
    got = p.memo["sky"] = (smooth(big, 0.12, 0.88), "colour, brightness and position")
    return got


def depth(p: Pic) -> tuple[np.ndarray, str]:
    """Relative depth, 1 = near."""
    if "depth" in p.memo:
        return p.memo["depth"]
    try:
        ans = ask(p, "depth", {}, 2048)
        d = read_gray((ans.files("depth") or ans.files("matte", "media"))[0], p.w, p.h, raw=True)
        lo, hi = np.percentile(d[:: max(1, p.h // 500), :: max(1, p.w // 500)], [0.5, 99.5])
        got = (np.clip((d - lo) / max(1e-3, hi - lo), 0, 1), "the depth model")
    except Missing as e:
        try:
            s, _ = subject(p)
        except UserError:
            s = np.zeros((p.h, p.w), np.float32)
        ramp = np.linspace(0.05, 0.6, p.h, dtype=np.float32)[:, None]
        got = (np.maximum(ramp * (1 - s), s * 0.9), f"a guess from the subject and height in the frame ({e.message})")
    p.memo["depth"] = got
    return got


# --------------------------------------------------------------------------- selections


NAMED = ("subject", "background", "person", "sky", "face", "skin", "hair", "eyes", "lips")
KINDS: dict[str, tuple[str, ...]] = {
    **{n: () for n in NAMED}, "object": ("point", "points", "box"), "linear": ("from", "to"), "radial": ("center", "size", "rotation"), "luminance": ("low", "high", "softness"),
    "color": ("color", "pick", "tolerance", "softness"), "depth": ("near", "far", "softness"), "brush": ("points", "strokes", "size", "soft"), "box": ("box", "radius"), "path": ("points", "smooth"),
    "image": ("path",),
}  # fmt: skip
COMMON = ("type", "invert", "feather", "mode", "expand", "opacity")


def select(p: Pic, spec: Any, where: str = "mask") -> tuple[np.ndarray, str]:
    """Any selection: a name, an object with 'type', or a list that is combined with mode add / subtract / intersect."""
    if isinstance(spec, list):
        if not spec:
            raise UserError(f"{where}: empty list")
        acc: np.ndarray | None = None
        names = []
        for i, s in enumerate(spec):
            m, n = select(p, s, f"{where}[{i}]")
            mode = s.get("mode", "add") if isinstance(s, dict) else "add"
            if mode not in ("add", "subtract", "intersect"):
                raise UserError(f"{where}[{i}]: mode {mode!r}", "Options: add, subtract, intersect")
            if acc is None:
                acc = m if mode != "subtract" else 1 - m
            else:
                acc = np.maximum(acc, m) if mode == "add" else acc * (1 - m) if mode == "subtract" else acc * m
            names.append(n if i == 0 else f"{mode} {n}")
        assert acc is not None
        return acc, ", ".join(names)
    s = {"type": spec} if isinstance(spec, str) else dict(spec) if isinstance(spec, dict) else None
    if s is None:
        raise UserError(f"{where}: expected a name, an object with 'type' or a list, got {spec!r}", f"Types: {', '.join(KINDS)}")
    t = {"luma": "luminance", "colour": "color", "gradient": "linear", "ellipse": "radial", "rect": "box", "people": "person", "file": "image"}.get(str(s.get("type")), s.get("type"))
    if t not in KINDS:
        raise UserError(f"{where}: unknown type {t!r}", f"Types: {', '.join(KINDS)}")
    bad = [k for k in s if k not in KINDS[t] and k not in COMMON]
    if bad:
        raise UserError(f"{where}: {t} has no {', '.join(map(repr, bad))}", f"Fields: {', '.join((*KINDS[t], *COMMON))}")
    m, how = _one(p, t, s, where)
    ex = float(s.get("expand", 0)) * p.k
    if abs(ex) >= 0.5:
        n = 2 * round(abs(ex)) + 1
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        m = cv2.dilate(m, el) if ex > 0 else cv2.erode(m, el)
    fe = float(s.get("feather", 0)) * p.k
    if fe > 0.3 and t not in ("linear", "radial"):
        m = gauss(m, fe / 2)
    if s.get("invert"):
        m = 1 - m
        how = f"everything except {how}"
    return np.clip(m * float(s.get("opacity", 1)), 0, 1), how


def _one(p: Pic, t: str, s: dict[str, Any], where: str) -> tuple[np.ndarray, str]:
    if t in ("subject", "person", "background"):
        m, how = subject(p, kind="person" if t == "person" else "auto")
        return (1 - m if t == "background" else m), f"the {t} ({how})"
    if t == "sky":
        m, how = sky(p)
        return m, f"the sky ({how})"
    if t == "face":
        return face_mask(p)
    if t == "skin":
        from .retouch import skin_area

        m, _, _, how = skin_area(p)
        return m, f"skin ({how})"
    if t in ("hair", "eyes", "lips"):
        m2 = face_parts(p).get(t)
        if m2 is None and t == "eyes":
            fs, _ = faces(p, need=True)
            m2 = np.zeros((p.h, p.w), np.float32)
            for f in fs:
                for x, y in f.eyes:
                    m2 = np.maximum(m2, ellipse(p, x, y, f.size * 0.11, f.size * 0.06, 0.4))
        if m2 is None:
            raise UserError(f"{where}: selecting {t} needs the face_parts media tool, and it found nothing here", "Use a brush, box or colour mask")
        return m2, t
    if t == "object":
        pts = s.get("points") or ([s["point"]] if s.get("point") else None)
        m, how = thing(p, s.get("box"), pts)
        return m, f"the object ({how})"
    if t == "linear":
        a, b = p.points([s.get("from", [0.5, 0]), s.get("to", [0.5, 0.5])], f"{where}.from/to")
        d = b - a
        n = float(d @ d)
        if n < 1:
            raise UserError(f"{where}: 'from' and 'to' are the same point")
        y, x = np.ogrid[0 : p.h, 0 : p.w]
        return (1 - smooth(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / n, 0, 1)).astype(np.float32), "a linear gradient"
    if t == "radial":
        c = p.points([s.get("center", [0.5, 0.5])], f"{where}.center")[0]
        z = s.get("size", [0.6, 0.6])
        z = [z, z] if isinstance(z, (int, float)) else z
        rx, ry = (float(z[0]) * p.w / 2, float(z[1]) * p.h / 2) if max(z) <= 3 else (z[0] / 2, z[1] / 2)
        fe = float(s.get("feather", 50))
        return ellipse(p, c[0], c[1], rx, ry, min(0.999, max(0.01, fe / 100)), float(s.get("rotation", 0))), "a radial gradient"
    if t == "luminance":
        y2 = luma(np.clip(p.a, 0, 1))
        lo, hi, so = float(s.get("low", 0)), float(s.get("high", 1)), max(1e-3, float(s.get("softness", 0.1)))
        m = smooth(y2, lo - so, lo) if lo > 0 else np.ones_like(y2)
        if hi < 1:
            m = m * (1 - smooth(y2, hi, hi + so))
        return gauss(m, 0.8 * p.k), f"brightness {lo:g} to {hi:g}"
    if t == "color":
        if s.get("pick") is not None:
            c3 = sample(p, s["pick"])
        elif s.get("color") is not None:
            c3 = p.ink(s["color"])[:3]
        else:
            raise UserError(f"{where}: a colour selection needs 'color' or 'pick': [x, y]")
        d = np.linalg.norm((oklab(np.clip(p.a[..., :3], 0, 1)) - oklab(c3)) * [0.6, 1.6, 1.6], axis=-1)
        tol, so = float(s.get("tolerance", 0.12)), max(1e-3, float(s.get("softness", 0.08)))
        return gauss((1 - smooth(d, tol, tol + so)).astype(np.float32), 0.8 * p.k), "a colour range"
    if t == "depth":
        d2, how = depth(p)
        lo, hi, so = float(s.get("far", 0)), float(s.get("near", 1)), max(1e-3, float(s.get("softness", 0.15)))
        m = (smooth(d2, lo - so, lo) if lo > 0 else np.ones_like(d2)) * ((1 - smooth(d2, hi, hi + so)) if hi < 1 else 1)
        return m, f"depth ({how})"
    if t == "image":
        f = Path(str(s.get("path", ""))).expanduser()
        if not f.is_file():
            raise UserError(f"{where}: mask file not found: {f}")
        return read_gray(str(f), p.w, p.h), f"the mask {f.name}"
    return _drawn(p, t, s, where)


def _drawn(p: Pic, t: str, s: dict[str, Any], where: str) -> tuple[np.ndarray, str]:
    from ..core.anim import EvalCtx
    from ..core.model import Mask
    from ..render.shapes import mask_shape

    size = np.array([p.w, p.h], float)
    if t == "box":
        x0, y0, x1, y1 = p.box(s.get("box"), f"{where}.box")
        mk = Mask(type="rect", x=(x0 + x1) / 2 / p.w, y=(y0 + y1) / 2 / p.h, w=(x1 - x0) / p.w, h=(y1 - y0) / p.h, radius=float(s.get("radius", 0)))
    elif t == "path":
        q = p.points(s.get("points") or [], f"{where}.points") / size
        mk = Mask(type="path", points=q.tolist(), smooth=bool(s.get("smooth", False)))
    else:
        rows = s.get("strokes") or [{"points": s.get("points") or [], "size": s.get("size", 0.06), "soft": s.get("soft", 0.5)}]
        st = []
        for r in rows:
            if not isinstance(r, dict) or not r.get("points"):
                raise UserError(f"{where}: a brush stroke needs points [[x, y], ...]")
            z = float(r.get("size", 0.06))
            st.append({**r, "soft": 0.5 * float(r.get("soft", 0.5)), "size": z / min(p.w, p.h) if z > 1 else z, "points": (p.points(r["points"], f"{where}.points") / size).tolist()})
        mk = Mask(type="brush", points=st)
    return mask_shape(mk, EvalCtx(), p.w, p.h, 1.0).astype(np.float32) / 255, {"box": "a box", "path": "an outline", "brush": "brush strokes"}[t]


def sample(p: Pic, at: Any) -> np.ndarray:
    """Average colour of a small patch around a point."""
    x, y = p.points([at], "pick")[0]
    r = max(1, round(min(p.w, p.h) * 0.004))
    x, y = int(np.clip(x, 0, p.w - 1)), int(np.clip(y, 0, p.h - 1))
    q = p.a[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1, :3].reshape(-1, 3)
    return np.median(q, 0).astype(np.float32)
