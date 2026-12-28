"""Culling: which photos of a shoot are worth keeping, and why. Nothing is changed; files are only read, and copied when asked."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..core.paths import cache_dir
from ..core.written import free, key, moved, remember
from ..media.images import _pil
from . import metadata
from .base import smooth
from .schema import N, T, step

if TYPE_CHECKING:
    from ..server.engine import Engine, JobState
    from ..server.tools import Out


@step("cull", "folder", "Sort a folder of photos: sharpness of the subject, light, closed eyes, duplicates; the best of every group of similar photos, with reasons. Needs a folder, pattern or list as input and is the only step of its call. output: a folder gets copies of the picks and the contact sheet, a .jpg gets the sheet only", {
    "similar": N(0.5, 0, 1, "higher puts more different photos into one group; 0 groups only copies"), "per_group": T("int", 1, 1, 20, "picks from each group"), "keep": T("int", None, 1, 100000, "at most this many picks in all"),
})  # fmt: skip
def cull(p: Any, o: dict[str, Any]) -> str:
    raise UserError("cull looks at many photos and is the only step of its call", "Pass a folder as input and edits=[{\"do\": \"cull\"}]")


@dataclass
class Shot:
    path: Path
    size: str = ""
    soft: float = 0.0  # blur of the subject: sigma in px, for large files in px of a copy with a 1800 px short side
    back: float | None = None  # the same for everything else
    shake: float = 1.0  # how much softer edges are in the worst direction
    light: float = 0.0
    blown: float = 0.0
    dark: float = 0.0
    faces: int = 0
    shut: int = 0
    unsure: int = 0
    turned: bool = False
    look: float = 0.0
    when: float | None = None
    digest: str = ""
    dhash: np.ndarray | None = None
    vec: np.ndarray | None = None
    thumb: np.ndarray | None = None
    score: float = 0.0
    why: list[str] = field(default_factory=list)
    faults: int = 0
    group: int = 0
    verdict: str = ""


# --------------------------------------------------------------------------- measuring


def pixels(path: Path) -> np.ndarray:
    """8-bit RGB, upright. RAW files give the preview the camera made, which is quick and shows the same focus."""
    from ..media.images import load_image
    from ..media.probe import RAW_EXT

    if path.suffix.lower() in RAW_EXT:
        import io

        import rawpy

        try:
            with rawpy.imread(str(path)) as raw:
                th = raw.extract_thumb()
            if th.format == rawpy.ThumbFormat.JPEG:
                from PIL import ImageOps

                with _pil().open(io.BytesIO(th.data)) as im:
                    if min(im.size) >= 1000:
                        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        except rawpy.LibRawError:
            pass
    elif path.suffix.lower() in (".jpg", ".jpeg"):
        b = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies the orientation
        if b is not None:
            return b[..., ::-1]
    a = load_image(str(path))
    return (np.clip(a[..., :3] * a[..., 3:] + 1 - a[..., 3:], 0, 1) * 255 + 0.5).astype(np.uint8)


def softness(g: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float] | None:
    """(sigma of the blur in px, how much softer the worst direction is), measured on the clearest edges: an edge that is blurred
    once more loses little when it was soft before and much when it was sharp. None without edges."""
    scale = 1.0
    g = g.astype(np.float32)
    for _ in range(5):
        if min(g.shape) < 40:
            return None
        a = cv2.GaussianBlur(g, (0, 0), 1.0)
        b = cv2.GaussianBlur(a, (0, 0), 1.0)
        gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=0.125)
        ga = np.hypot(gx, gy)
        gb = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=0.125))
        flat = np.abs(cv2.filter2D(g, -1, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6))
        noise = float(np.median(flat)) * 1.48 * 0.2  # what the grain alone adds to a gradient
        on = np.ones(g.shape, bool) if mask is None else cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if on.sum() < 400:
            return None
        crest = on & (ga >= cv2.dilate(ga, np.ones((3, 3), np.uint8)) * 0.985)  # the middle of an edge, not its foot
        way = (np.degrees(np.arctan2(gy, gx)) % 180 / 45).astype(np.uint8) % 4
        clear = max(float(np.percentile(ga[on], 96)), 0.6)
        ridge = np.zeros(g.shape, bool)
        parts = []
        for i in range(4):  # each direction by its own best edges: movement blurs only those across it, and then they are the weak ones
            mine = on & (way == i)
            if mine.sum() < 60:
                continue
            pick = crest & mine & (ga >= max(float(np.percentile(ga[mine], 96)), clear * 0.15, noise * 6))
            if pick.sum() > 7:
                ridge |= pick
                r = np.maximum(ga[pick] / np.maximum(gb[pick], 1e-3), 1.0005)
                parts.append(float(np.percentile(np.sqrt(np.maximum(1 / (r * r - 1) - 1.0, 0.04)), 35)))
        if not parts or ridge.sum() < 16:
            if min(g.shape) < 160:
                return None
            g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            scale *= 2
            continue
        mid = float(np.mean(parts))
        weak = float(np.median(ga[ridge])) / max(noise, 0.02)
        if min(g.shape) >= 160 and (mid > 3.0 or weak < 7 or (weak < 16 and mid > 1.2)):  # too soft or too grainy to measure here: look from further away
            g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            scale *= 2
            continue
        return (mid + max(parts)) / 2 * scale, (max(parts) + 0.3) / (min(parts) + 0.3)
    return None


def _hash(g: np.ndarray) -> np.ndarray:
    s = cv2.resize(cv2.GaussianBlur(g, (0, 0), max(1.0, g.shape[1] / 60)), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return (s[:, 1:] > s[:, :-1]).ravel()


def _when(path: Path) -> float | None:
    sub = metadata.read(path).exif.get(34665)
    if not sub or 36867 not in sub[2]:
        return None
    try:
        t = datetime.strptime(sub[2][36867][2].decode("ascii", "ignore").strip("\0 "), "%Y:%m:%d %H:%M:%S").timestamp()
        part = sub[2].get(37521)
        return t + (float("0." + part[2].decode("ascii", "ignore").strip("\0 ")) if part else 0.0)
    except ValueError:
        return None


def lids(bgra: np.ndarray, q: Any) -> str:
    """open, shut or unsure. The outline of a narrow eye and that of a closed one look alike, so the face model has the second word."""
    if q.eyes >= 0.20:
        return "open"
    from ..ai.tools_vision import PARTS, parse_face

    try:
        lab, _ = parse_face(bgra, q.box, q.roll)
    except UserError:  # model not there
        return "shut" if q.eyes < 0.135 else "unsure" if q.eyes < 0.17 else "open"
    seen = max(int((lab == k).sum()) for k in PARTS["eyes"])  # of 512 x 512
    if seen >= 60:
        return "unsure" if q.eyes < 0.15 else "open"
    clear = (q.box[3] - q.box[1]) * bgra.shape[0] > 150 and abs(q.yaw) < 0.7 and (lab == PARTS["glasses"][0]).sum() < 500
    return "shut" if seen < 15 and (clear or q.eyes < 0.12) else "unsure"  # a laugh narrows the eyes too: when in doubt, the photo is not thrown away


def look(path: Path, embed: Any) -> Shot:
    from ..ai import _vision_faces as F
    from ..ai._vision_apple import apple

    s = Shot(path, digest=hashlib.sha1(path.read_bytes()).hexdigest(), when=_when(path))
    a = pixels(path)
    h, w = a.shape[:2]
    s.size = f"{w}x{h}"
    k = max(1.0, min(w, h) / 1800)
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    f = min(1.0, 1600 / max(w, h))
    v = cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else a
    vh, vw = v.shape[:2]
    bgra = np.dstack([v[..., ::-1], np.full((vh, vw), 255, np.uint8)])
    r = apple().call("vision", img=np.ascontiguousarray(bgra), do=["faces", "objects", "attention", "aesthetics"])
    s.look = float(r.get("aesthetics", {}).get("score", 0.0))
    fs = [F.measure(q, 0.0, vw, vh) for q in r.get("faces", []) if q["conf"] > 0.4]
    big = max((q.box[3] - q.box[1] for q in fs), default=0.0)
    fs = [q for q in fs if q.box[3] - q.box[1] > max(0.5 * big, 0.035)]
    s.faces = len(fs)
    subject = np.zeros((vh, vw), np.uint8)
    got: tuple[float, float] | None = None
    if fs:
        marks = []
        for q in fs:
            x0, y0, x1, y1 = q.box[0] * w, q.box[1] * h, q.box[2] * w, q.box[3] * h
            subject[int(max(0, q.box[1]) * vh) : int(q.box[3] * vh) + 1, int(max(0, q.box[0]) * vw) : int(q.box[2] * vw) + 1] = 1
            size = y1 - y0
            eyes = [np.mean(q.marks[n], 0) * [w, h] for n in ("left_eye", "right_eye") if q.marks.get(n)]
            cx, cy = np.mean(eyes, 0) if eyes else ((x0 + x1) / 2, y0 + size * 0.4)
            crop = g[int(max(0, cy - size * 0.28)) : int(cy + size * 0.5), int(max(0, cx - size * 0.45)) : int(cx + size * 0.45)]  # eyes, nose and mouth
            if (m := softness(crop) or softness(g[int(max(0, y0 - size * 0.3)) : int(y1 + size * 0.5), int(max(0, x0 - size * 0.3)) : int(x1 + size * 0.3)])) is not None:
                marks.append((size, m))
            if eyes and abs(q.yaw) < 0.8 and (m is None or m[0] / k < 2.2):  # lids cannot be read in a blur
                state = lids(np.ascontiguousarray(bgra), q)
                s.shut += state == "shut"
                s.unsure += state == "unsure"
            s.turned |= abs(q.yaw) > 0.9
        if marks:  # a group photo is as sharp as its people on average, the nearest counting most
            t = sum(z for z, _ in marks)
            got = (sum(z * m[0] for z, m in marks) / t, sum(z * m[1] for z, m in marks) / t)
    else:
        m = cv2.resize(np.asarray(r["objects"]["map"], np.float32), (vw, vh)) if "objects" in r else np.zeros((vh, vw), np.float32)
        if m.max() < 0.15:
            m = cv2.resize(np.asarray(r["attention"]["map"], np.float32), (vw, vh))
        subject = (m > 0.4 * m.max()).astype(np.uint8) if m.max() > 0.05 else np.ones((vh, vw), np.uint8)
    small = cv2.resize(g, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else g
    if got is None and subject.any():
        ys, xs = np.nonzero(subject.any(1))[0], np.nonzero(subject.any(0))[0]
        cut = slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)
        part = g[round(ys[0] * h / vh) : round((ys[-1] + 1) * h / vh), round(xs[0] * w / vw) : round((xs[-1] + 1) * w / vw)]
        z = min(1.0, (8e6 / part.size) ** 0.5)
        got = softness(cv2.resize(part, None, fx=z, fy=z, interpolation=cv2.INTER_AREA) if z < 1 else part, subject[cut])
        got = got and (got[0] / z, got[1])
    if got is None and (m2 := softness(small)):
        got = m2[0] * k, m2[1]
    s.soft, s.shake = (got[0] / k, got[1]) if got else (9.0, 1.0)
    rest = cv2.dilate(subject, np.ones((25, 25), np.uint8)) == 0
    if rest.mean() > 0.15 and (q2 := softness(small, rest.astype(np.uint8))):
        s.back = q2[0]
    y = cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    on = y[subject > 0]
    s.light = float(np.median(on)) if on.size else float(np.median(y))
    s.blown = float(((v.min(-1) >= 253)[subject > 0]).mean()) if on.size else 0.0
    s.blown = max(s.blown, float((v.min(-1) >= 253).mean()) * 0.6)
    s.dark = float((y < 0.02).mean())
    s.dhash = _hash(cv2.cvtColor(v, cv2.COLOR_RGB2GRAY))
    if embed is not None:
        t = cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = t ** float(np.clip(np.log(0.42) / np.log(np.clip(np.median(t), 0.01, 0.97)), 0.25, 4))  # the same scene in other light stays the same scene
        s.vec = embed([np.ascontiguousarray((t[..., ::-1] * 255).astype(np.uint8))])[0].astype(np.float32)
        s.vec /= np.linalg.norm(s.vec) + 1e-9
    z = 460 / max(vw, vh)
    s.thumb = cv2.resize(v, (max(1, round(vw * z)), max(1, round(vh * z))), interpolation=cv2.INTER_AREA)
    return s


# --------------------------------------------------------------------------- judging


def judge(s: Shot) -> None:
    """Score 0..100 and the reasons in words."""
    sharp = float(1 - smooth(np.array(s.soft), 0.5, 2.6))
    light = float(smooth(np.array(s.light), 0.08, 0.28) * (1 - 0.8 * smooth(np.array(s.light), 0.82, 0.95))) * float(1 - 0.7 * smooth(np.array(s.blown), 0.02, 0.2)) * float(1 - 0.5 * smooth(np.array(s.dark), 0.3, 0.7))
    parts = [(sharp, 0.45), (light, 0.22), (float(np.clip(s.look * 0.5 + 0.5, 0, 1)), 0.18)]
    if s.faces:
        parts.append((1 - min(1.0, (s.shut + 0.4 * s.unsure) / s.faces * (1.0 if s.faces == 1 else 1.4)), 0.25))
    v = sum(a * b for a, b in parts) / sum(b for _, b in parts)
    s.score = round(100 * v * (0.35 + 0.65 * smooth(np.array(sharp), 0.0, 0.45).item()), 1)
    who = "face" if s.faces == 1 else "faces" if s.faces else "subject"
    why = s.why
    if s.soft > 1.7:
        if s.back is not None and s.back < 0.6 * s.soft and s.back < 1.6:
            why.append(f"focus missed: the background is sharper than the {who}")
        elif s.shake > 1.7:
            why.append(f"{who} blurred by movement")
        else:
            why.append(f"{who} {'blurred' if s.soft > 2.6 else 'soft'}")
        s.faults += 2 if s.soft > 2.3 else 1
    elif s.soft < 1.0:
        why.append(f"sharp {who}")
    if s.shut:
        why.append("eyes closed" if s.faces == 1 else f"{s.shut} of {s.faces} people with closed eyes")
        s.faults += 2 if s.shut * 2 >= s.faces else 1
    elif s.unsure:
        why.append("eyes perhaps half closed")
    if s.light < 0.13:
        why.append(f"{who} too dark")
        s.faults += 2 if s.light < 0.07 else 1
    elif s.light > 0.9 or s.blown > 0.12:
        why.append(f"burnt out ({s.blown * 100:.0f}% of the {who} is pure white)" if s.blown > 0.03 else f"{who} too bright")
        s.faults += 1
    if s.look > 0.35:
        why.append("pleasing picture")


def together(shots: list[Shot], similar: float) -> None:
    """Number the groups. Copies always belong together; similar photos do when the pictures agree, more easily when they were taken seconds apart."""
    n = len(shots)
    far = np.ones((n, n), np.float32)
    for i, a in enumerate(shots):
        far[i, i] = 0
        for j in range(i):
            b = shots[j]
            assert a.dhash is not None and b.dhash is not None
            bits = float((a.dhash != b.dhash).mean())
            if a.digest == b.digest:
                d = 0.0
            else:
                cos = float(a.vec @ b.vec) if a.vec is not None and b.vec is not None else 1 - bits * 1.2
                gap = abs(a.when - b.when) if a.when is not None and b.when is not None else None
                need = 0.94 - 0.16 * (similar - 0.5) - (0.07 if gap is not None and gap < 15 else 0.0) + (0.03 if gap is not None and gap > 3600 else 0.0)
                need -= 0.20 if bits < 0.13 else 0.05 if bits < 0.22 else 0.0  # the same framing, perhaps blurred or in other light
                d = 0.02 if bits < 0.035 and cos > 0.95 else 0.5 * (1 - cos) / max(1e-3, 1 - need) if similar > 0 else 1.0
            far[i, j] = far[j, i] = min(1.0, d)
    if n == 1:
        shots[0].group = 1
        return
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    ids = fcluster(linkage(squareform(far, checks=False), "average"), 0.5, "distance")
    order = {g: i + 1 for i, g in enumerate(sorted(set(ids), key=lambda g: -max(s.score for s, q in zip(shots, ids) if q == g)))}
    for s, g in zip(shots, ids):
        s.group = order[g]


def decide(shots: list[Shot], per_group: int, keep: int | None) -> None:
    groups: dict[int, list[Shot]] = {}
    for s in shots:
        groups.setdefault(s.group, []).append(s)
    for g in groups.values():
        g.sort(key=lambda s: (-s.score, s.path.name))
        seen: dict[str, str] = {}
        picks = 0
        for s in g:
            if s.digest in seen:
                s.verdict = "duplicate"
                s.why.insert(0, f"identical to {seen[s.digest]}")
                continue
            seen[s.digest] = s.path.name
            if s.faults >= 2:
                s.verdict = "reject"
            elif picks < per_group:
                s.verdict = "pick"
                picks += 1
                if len(g) > 1:
                    s.why.insert(0, f"best of {len(g)} similar")
            else:
                s.verdict = "similar"
                s.why.insert(0, f"{g[0].path.name} is better" + _than(g[0], s))
    if keep:
        for s in sorted((s for s in shots if s.verdict == "pick"), key=lambda s: -s.score)[keep:]:
            s.verdict = "reserve"


def _than(best: Shot, s: Shot) -> str:
    """The clearest difference between two similar photos."""
    diff = {
        "sharper": (s.soft - best.soft) / 0.5, "eyes open": 3.0 * (s.shut > best.shut) + 1.2 * (s.unsure > best.unsure), "better light": (abs(s.light - 0.45) - abs(best.light - 0.45)) / 0.12, "less burnt out": (s.blown - best.blown) / 0.03,
        "nicer picture": (best.look - s.look) / 0.6,
    }  # fmt: skip
    name, v = max(diff.items(), key=lambda q: q[1])
    return f" ({name})" if v > 0.6 else " by a little"


# --------------------------------------------------------------------------- the call

MARK = {"pick": (46, 204, 113), "reserve": (110, 170, 130), "similar": (120, 120, 120), "duplicate": (120, 120, 120), "reject": (226, 62, 62)}


def sheets(shots: list[Shot], per_page: int = 40, pages: int = 3) -> list[bytes]:
    from ..server import visual as vis
    from ..server.engine import jpeg

    out = []
    for i in range(0, min(len(shots), per_page * pages), per_page):
        cells, names = [], []
        page = shots[i : i + per_page]
        r = float(np.clip(np.median([s.thumb.shape[1] / s.thumb.shape[0] for s in page if s.thumb is not None]), 0.7, 2.2))
        ch = 330
        cw = round(ch * r)
        for s in page:
            assert s.thumb is not None
            c = np.full((ch, cw, 4), (22, 22, 22, 255), np.uint8)
            t = vis.fit(np.dstack([s.thumb, np.full(s.thumb.shape[:2], 255, np.uint8)]), cw - 12, ch - 12)
            c[:, :, :3] = MARK[s.verdict]
            c[6:-6, 6:-6, :3] = 22
            y, x = (ch - t.shape[0]) // 2, (cw - t.shape[1]) // 2
            c[y : y + t.shape[0], x : x + t.shape[1]] = t
            cells.append(c)
            names.append(f"{s.group} · {s.path.stem[:18]} · {s.score:.0f} {s.verdict}")
        out.append(jpeg(vis.sheet(cells, names, 1560, 1560), 86))
    return out


def run(eng: Engine, files: list[Path], dest: Path | None, o: dict[str, Any]) -> Out:
    from ..server.tools import Out

    if len(files) < 2:
        raise UserError("cull compares photos and found only one", "Pass a folder, a pattern or a list")
    if dest is not None and dest.suffix and dest.suffix.lower() not in (".jpg", ".jpeg"):
        raise UserError("The output of cull is a folder for the picks, or a .jpg for the contact sheet")
    made: list[bytes] = []

    def go(j: JobState) -> dict[str, Any]:
        try:
            from ..ai._vision_text import embed_pictures as embed
        except ImportError:
            embed = None
        notes, shots, bad = [], [], []
        for i, f in enumerate(files):
            if j.cancel.is_set():
                raise UserError(f"Cancelled after {i} of {len(files)} photos")
            eng.update(j, 0.95 * i / len(files), f"{i + 1}/{len(files)} {f.name}")
            try:
                try:
                    shots.append(look(f, embed))
                except UserError as e:
                    if embed is None or "vision helper" in str(e):
                        raise
                    embed = None  # no model for pictures: outlines alone decide what is similar
                    notes.append(f"Similar photos were found by their outlines only ({e.message})")
                    shots.append(look(f, None))
            except (UserError, OSError, cv2.error) as e:
                bad.append({"file": f.name, "error": str(e).splitlines()[0]})
        if not shots:
            raise UserError(f"None of the {len(files)} photos could be read. First: {bad[0]['file']}: {bad[0]['error']}")
        for s in shots:
            judge(s)
        together(shots, o["similar"])
        decide(shots, o["per_group"], o["keep"])
        rank = {"pick": 0, "reserve": 1, "similar": 2, "duplicate": 3, "reject": 4}
        shots.sort(key=lambda s: (rank[s.verdict], -s.score, s.path.name))
        made.extend(sheets(sorted(shots, key=lambda s: (s.group, rank[s.verdict], -s.score))))
        size = {g: sum(s.group == g for s in shots) for g in {s.group for s in shots}}
        rows = [{"rank": i + 1, "file": s.path.name, "verdict": s.verdict, "score": s.score, "why": ", ".join(s.why) or "nothing special", **({"group": s.group} if size[s.group] > 1 else {})} for i, s in enumerate(shots)]
        full = [{**r, "path": str(s.path), "group": s.group, "size": s.size, "blur_px": round(s.soft, 2), "background_blur_px": s.back and round(s.back, 2), "brightness": round(s.light, 2), "burnt_out": round(s.blown, 3), "faces": s.faces, "eyes_closed": s.shut} for r, s in zip(rows, shots)]
        d: dict[str, Any] = {"photos": len(shots), **{v: n for v in rank if (n := sum(s.verdict == v for s in shots))}, "groups_of_similar": sum(n > 1 for n in size.values()), "ranked": rows[:120]}
        where = cache_dir("photo") / f"cull-{hashlib.sha1(''.join(s.digest for s in shots).encode()).hexdigest()[:12]}.json"
        if dest is not None and not dest.suffix:
            dest.mkdir(parents=True, exist_ok=True)
            copied = 0
            for s in shots:
                if s.verdict == "pick":
                    to = dest / s.path.name
                    if to.exists() and to.resolve() != s.path.resolve() and hashlib.sha1(to.read_bytes()).hexdigest() != s.digest:
                        to = dest / f"{s.path.stem}-{s.digest[:6]}{s.path.suffix}"
                    if not to.exists():
                        shutil.copy2(s.path, to)
                    copied += 1
            d["copied"] = f"{copied} picks to {dest}"
            where = free(dest / "culling.json")
        base = where.with_suffix(".jpg") if dest is None else dest if dest.suffix else dest / "contact-sheet.jpg"
        base.parent.mkdir(parents=True, exist_ok=True)
        names = [base if i == 0 else base.with_stem(f"{base.stem}-{i + 1}") for i in range(len(made))]
        used: set[str] = set()
        notes += [q] if dest is not None and not dest.suffix and (q := moved(dest / "culling.json", where)) else []
        for i, f in enumerate(names):  # only the file the caller named may be written over
            names[i] = f if dest is not None and dest.suffix and i == 0 else free(f, used)
            used.add(key(names[i]))
            notes += [q] if (q := moved(f, names[i])) else []
        for f, b in zip(names, made):
            f.write_bytes(b)
            remember(f)
        d["contact_sheet"] = [str(f) for f in names] if len(names) > 1 else str(names[0])
        where.write_text(json.dumps(full, indent=1, ensure_ascii=False))
        remember(where)
        d["details"] = str(where)
        if len(rows) > 120:
            notes.append(f"The list ends at 120 of {len(rows)}; details has all")
        if bad:
            d["failed"] = bad
        notes.append("Labels on the sheet: group, name, score. Green is a pick, grey is like a better one, red has a fault. Look at close calls yourself")
        d["notes"] = notes
        return d

    d = eng.wait(eng.submit("photo", f"cull {len(files)} photos", go), 280)
    return Out(d, [(b, "image/jpeg") for b in made])
