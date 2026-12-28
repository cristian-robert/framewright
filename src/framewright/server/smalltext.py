"""Text inside screen recordings that is too small to read on a phone: its height on the final canvas, and the zoom that would help."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.anim import EvalCtx, num
from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, Sequence
from ..core.paths import projects_dir, reading_file, write_private
from ..core.retime import source_time
from ..core.timecode import fmt
from ..media.shown import Film, facts, shown
from .damage import bands
from .pace import Add, Strip

READ, HARD = 20.0, 14.0  # px on a canvas with a short side of 1080
AIM = 30.0
LOOKS = 5  # recordings read per check


@dataclass
class Shot:
    """A video as the viewer sees it at one moment: where its whole picture lies on the canvas."""

    clip: Clip
    inner: Clip
    asset: Asset
    src: float
    at: float
    box: tuple[float, float, float, float]  # x, y, w, h in canvas px
    window: tuple[float, float, float, float]  # visible part, x0, y0, x1, y1


def _placed(doc: Project, seq: Sequence, c: Clip, t: float) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """The picture of a clip on its canvas and the part of it that shows, at a clip time."""
    from ..ops.clips import picture_box
    from ..ops.registry import Ed

    x, y, w, h = picture_box(Ed(doc, seq), c, t)
    k = EvalCtx(t=t, dur=c.duration, T=c.start + t, fps=seq.fps, w=seq.width, h=seq.height)
    l, r, tp, b = (num(v, k) for v in (c.crop.left, c.crop.right, c.crop.top, c.crop.bottom))
    win = (max(0.0, x + l * w), max(0.0, y + tp * h), min(float(seq.width), x + w - r * w), min(float(seq.height), y + h - b * h))
    if c.view:
        z = max(0.01, num(c.view.zoom, k))
        x, y, w, h = x + w / 2 - num(c.view.x, k) * w * z, y + h / 2 - num(c.view.y, k) * h * z, w * z, h * z
    return (x, y, w, h), win


def _seen(doc: Project, seq: Sequence, c: Clip, t: float, depth: int = 0) -> Iterator[Shot]:
    """The videos in a clip at a clip time, with where they lie on the canvas; also those inside nested sequences."""
    if c.kind == "video" and c.asset in doc.assets and c.retime.remap is None:
        a = doc.assets[c.asset]
        yield Shot(c, c, a, source_time(c, t, a.duration or None), c.start + t, *_placed(doc, seq, c, t))
    elif c.kind == "sequence" and depth < 2 and c.sequence in doc.sequences:
        sub, u = doc.sequences[c.sequence], source_time(c, t)
        (x, y, w, h), win = _placed(doc, seq, c, t)
        kx, ky = w / sub.width, h / sub.height
        for q in _playing(sub, u):
            for s in _seen(doc, sub, q, u - q.start, depth + 1):
                v = (x + s.window[0] * kx, y + s.window[1] * ky, x + s.window[2] * kx, y + s.window[3] * ky)
                box = (x + s.box[0] * kx, y + s.box[1] * ky, s.box[2] * kx, s.box[3] * ky)
                yield Shot(c, s.inner, s.asset, s.src, c.start + t, box, (max(v[0], win[0]), max(v[1], win[1]), min(v[2], win[2]), min(v[3], win[3])))


def _playing(seq: Sequence, t: float) -> list[Clip]:
    return [c for tr in seq.tracks if tr.type == "video" and not tr.hidden for c in tr.clips if c.enabled and c.start <= t < c.end]


def _shots(doc: Project, seq: Sequence) -> Iterator[tuple[Clip, list[Shot]]]:
    """Every video on the timeline with a few moments of it."""
    for tr in seq.tracks:
        for c in tr.clips:
            if tr.type != "video" or tr.hidden or not c.enabled or c.duration < 0.5 or c.kind not in ("video", "sequence"):
                continue
            by: dict[str, list[Shot]] = {}
            for k in range(8):
                for s in _seen(doc, seq, c, c.duration * (k + 0.5) / 8):
                    by.setdefault(s.inner.id, []).append(s)
            for shots in by.values():
                yield c, shots


def _flat(strip: Strip, s: Shot, seq: Sequence) -> float:
    """Share of the visible picture without any texture: screens have large even areas, camera pictures have hardly any."""
    g = strip.gray[int(np.argmin(np.abs(strip.t - s.at)))]
    k = g.shape[1] / seq.width
    x0, y0, x1, y1 = (int(v * k) for v in s.window)
    p = g[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if p.shape[0] < 12 or p.shape[1] < 12:
        return 0.0
    f = p.astype(np.int16)
    e = np.maximum(np.abs(np.diff(f, axis=1))[:-1], np.abs(np.diff(f, axis=0))[:, :-1])
    return float((e <= 1).mean())


def _lines(doc: Project, asset: Asset, t: float) -> list[dict[str, Any]]:
    """Lines of text in one frame of a file, without what is covered. Kept, so the next check does not read again."""
    a = shown(doc, asset)
    f = reading_file(f"{json.dumps(facts(a))}|{t:.1f}|2")
    if f.exists():
        return json.loads(f.read_text())
    from ..ai._vision_apple import apple

    with Film(a) as film:
        img = film.frame(round(t, 1))[..., [2, 1, 0, 3]]
    k = min(1.0, 2600 / max(img.shape[:2]))
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    got = apple().call("vision", img=np.ascontiguousarray(img), do=["text"], langs=[], min_height=0.0, words=False)["text"]
    out = [{"text": q["text"], "box": [round(float(v), 4) for v in q["box"]]} for q in got if q["conf"] >= 0.3 and len(q["text"].strip()) >= 3]
    write_private(f, json.dumps(out, ensure_ascii=False))
    return out


def _known_screen(doc: Project, a: Asset) -> bool:
    d = projects_dir() / doc.id / "analysis"
    return any((d / i / f"{k}.json").exists() for i in (a.id, a.derived_from or a.id) for k in ("taps", "detect_cursor"))


def _clicks(doc: Project, a: Asset) -> list[dict[str, Any]]:
    d = projects_dir() / doc.id / "analysis"
    for i in (a.id, a.derived_from or a.id):
        for k in ("taps", "detect_cursor"):
            f = d / i / f"{k}.json"
            if f.exists():
                return list(json.loads(f.read_text()).get("clicks", []))
    return []


def _focus(boxes: list[list[float]], z: float) -> tuple[float, float]:
    """The point whose surroundings, at this zoom, hold the most text."""
    mid = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0]) for b in boxes]
    r = 0.5 / z
    best = max(mid, key=lambda m: sum(w for x, y, w in mid if abs(x - m[0]) < r and abs(y - m[1]) < r))
    near = [(x, y) for x, y, _ in mid if abs(x - best[0]) < r and abs(y - best[1]) < r]
    return round(float(np.mean([p[0] for p in near])), 2), round(float(np.mean([p[1] for p in near])), 2)


def _evenness(seq: Sequence, strip: Strip, shots: list[Shot]) -> float:
    """In the middle of all moments of a clip: 0.5 to 0.86 on app and page recordings, 0.04 to 0.32 on film."""
    return float(np.median([_flat(strip, s, seq) for s in shots]))


def over_recorded_text(engine: Any, doc: Project, seq: Sequence, strip: Strip, screens: set[str], add: Add) -> None:
    """Titles without a background of their own that stand on the text of a recording: neither can be read."""
    looks = 0
    for i, tr in enumerate(seq.tracks):
        if tr.type != "video" or tr.hidden:
            continue
        for c in tr.clips:
            if c.kind != "text" or not c.enabled or not c.text or c.text.box or c.duration < 0.8 or looks >= LOOKS:
                continue
            t = c.start + 0.6 * c.duration
            below = [s for u in seq.tracks[:i] if u.type == "video" and not u.hidden for q in u.clips if q.enabled and q.start <= t < q.end and q.kind in ("video", "sequence") for s in _seen(doc, seq, q, t - q.start)]
            if not below:
                continue
            a = engine.frames(strip.light, seq.id, [t], 540, {c.id}, transparent=True)[0][..., 3] > 110
            k = seq.width / a.shape[1]
            lines = [(y0 * k, y1 * k, x0 * k, x1 * k) for y0, y1, x0, x1 in bands(a)]
            s = below[-1]
            if not any(min(y1, s.window[3]) - max(y0, s.window[1]) > 0.5 * (y1 - y0) and min(x1, s.window[2]) - max(x0, s.window[0]) > 0.3 * (x1 - x0) for y0, y1, x0, x1 in lines) or s.inner.id not in screens:
                continue
            looks += 1
            try:
                read = _lines(doc, s.asset, s.src)
            except UserError:
                return
            x, y, w, h = s.box
            for q in read:
                b = (y + q["box"][1] * h, y + q["box"][3] * h, x + q["box"][0] * w, x + q["box"][2] * w)
                if b[1] > s.window[3] or b[0] < s.window[1]:
                    continue
                if any(min(y1, b[1]) - max(y0, b[0]) > 0.15 * min(y1 - y0, b[1] - b[0]) and min(x1, b[3]) - max(x0, b[2]) > 0.15 * min(x1 - x0, b[3] - b[2]) for y0, y1, x0, x1 in lines):
                    add("warning", f'Text stands on text of the recording: "{c.text.text.splitlines()[0][:32]}" on "{q["text"][:32]}"', t, c.id, "move it to a calm place, give it a box, or dim the recording under it")
                    break


def run(engine: Any, doc: Project, seq: Sequence, strip: Strip, add: Add) -> None:
    clips = [(c, shots, _evenness(seq, strip, shots)) for c, shots in _shots(doc, seq)]
    over_recorded_text(engine, doc, seq, strip, {shots[0].inner.id for _, shots, flat in clips if flat >= 0.25}, add)
    unit = min(seq.width, seq.height) / 1080
    todo: list[tuple[float, Shot]] = []
    for c, shots, flat in clips:
        if flat < 0.42 and not (flat >= 0.25 and _known_screen(doc, shots[0].asset)):
            continue
        best = max(shots, key=lambda s: s.box[3])  # its closest moment: if that can be read, the wide view may be small
        long = [s for s in shots if s.box[3] > 0.97 * best.box[3]]
        todo.append((c.duration, long[len(long) // 2]))
    seen: list[tuple[str, float, float]] = []
    small: dict[str, list[tuple[float, Shot, str]]] = {}
    for _, s in sorted(todo, key=lambda q: -q[0]):
        if len(seen) >= LOOKS:
            break
        if any(p == s.asset.path and abs(t - s.src) < 3 and abs(h - s.box[3]) < 0.1 * h for p, t, h in seen):
            continue
        seen.append((s.asset.path, s.src, s.box[3]))
        try:
            lines = _lines(doc, s.asset, s.src)
        except UserError:  # no reader on this Mac: nothing is claimed
            return
        x, y, w, h = s.box
        shown = [q for q in lines if s.window[0] <= x + (q["box"][0] + q["box"][2]) / 2 * w <= s.window[2] and s.window[1] <= y + (q["box"][1] + q["box"][3]) / 2 * h <= s.window[3]]
        if len(shown) < 4:
            continue
        size = float(np.median([(q["box"][3] - q["box"][1]) * h for q in shown])) / unit
        if size >= READ:
            continue
        z = min(3.0, AIM / size)
        click = next((q for q in _clicks(doc, s.asset) if abs(float(q["t"]) - s.src) < s.clip.duration), None)
        fx, fy = (round(float(click["x"]), 2), round(float(click["y"]), 2)) if click else _focus([q["box"] for q in shown], z)
        zoom = f'{{"op":"zoom","clip":"{s.inner.id}","to":{z:.1f},"focus":[{fx},{fy}],"of":"picture"}}'
        where = f" in sequence {s.clip.sequence}" if s.inner is not s.clip else ""
        more = "" if AIM / size <= 3 else f"; even then it is {size * z:.0f} px, so record that part again in a narrow window"
        small.setdefault(s.asset.path, []).append((size, s, f"zoom {z:.1f}x: {zoom}{where}{more}"))
    for path, found in small.items():  # one finding for each recording, at its worst
        size, s, fix = min(found, key=lambda q: q[0])
        also = f" (also at {', '.join(fmt(q.at) for _, q, _ in found if q is not s)})" if len(found) > 1 else ""
        add("warning" if size < HARD else "info", f"Text in the recording {Path(path).name[:40]} is about {size:.0f} px tall on a 1080 canvas{also}; on a phone it needs {AIM:.0f}", s.at, s.clip.id, fix)
