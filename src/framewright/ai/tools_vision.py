"""See and measure pictures: mattes, tracking, faces, reframing, depth, text, search. Everything runs on this Mac."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset
from ..media.shown import picture
from . import _vision_models  # noqa: F401  (registers the model files)
from ._vision_util import cuts_of, shots_of
from .registry import Job, NewAsset, P, Result, tool

RANGE = {
    "start": P(0.0, 0, None, "Start of the part to process, seconds in the source"),
    "end": P(None, desc="End of the part to process; empty = to the end"),
}

# --------------------------------------------------------------------------- mattes


def write_matte(job: Job, src: Any, name: str, items: Iterator[tuple[Any, np.ndarray]], a: float, b: float | None) -> str:
    """Matte video with the source's length: outside the processed part it is black."""
    from ._vision_io import Sink

    path = job.file(name)
    black = np.zeros((src.h // 2 * 2, src.w // 2 * 2), np.uint8)
    # readers take the frame rate from the file, so every frame outside the range is written too
    times = src.times() if a > 0 or b is not None else []
    with Sink(path, src, kind="matte") as out:
        lead: int | None = None
        end = -1
        for f, alpha in items:
            if lead is None:
                lead = f.pts
                for t in times:
                    if t < lead:
                        out.write(black, t)
            out.write((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8), f.pts, f.dur)
            end = f.pts
        for t in times:
            if t > end:
                out.write(black, t)
    return path


def soften(alpha: np.ndarray, feather: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(alpha, (0, 0), feather / 2) if feather > 0.2 else alpha


def bgra8(asset: Asset) -> tuple[np.ndarray, np.ndarray]:
    """A still as BGRA bytes over white, and the float RGBA original."""
    im = picture(asset, 2048 if asset.kind == "svg" else None)
    rgb = im[..., :3] * im[..., 3:] + (1 - im[..., 3:])
    out = np.empty((*im.shape[:2], 4), np.uint8)
    out[..., :3] = (np.clip(rgb[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    out[..., 3] = 255
    return out, im


@tool(
    "remove_background", "video,image", "Cut a person or the main subject out of the background (matte for transparent, blurred or replaced backgrounds)",
    {
        "subject": P("person", options=["person", "auto"], desc="person = all people; auto = whatever stands out (product, animal, object)"),
        "quality": P("fast", options=["fast", "best"], desc="best looks better at hair and thin parts and takes roughly 5 to 10 times longer"),
        "feather": P(0.0, 0, 50, "Extra softness of the edge in source pixels"),
        "refine": P(1.0, 0, 1, "How strongly the edge follows picture detail"),
        "stability": P(1.0, 0, 1, "Flicker removal for video"),
        **RANGE,
    },
    returns="a matte asset (white = subject); for images also a cut-out PNG", category="matte", models=("birefnet-lite", "birefnet-matting"),
)  # fmt: skip
def remove_background(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_matte import Matter, steady
    from ._vision_util import Cuts, foreground

    dl = lambda f, m: job.progress(0.02, m)
    if asset.kind == "image":
        from ..media.images import save_image

        img, im = bgra8(asset)
        job.progress(0.1, "finding the subject")
        a = Matter(p["subject"], p["quality"], p["refine"], True, dl)(img)
        a = soften(np.clip(a, 0, 1), p["feather"])
        if float(a.max()) < 0.3:
            raise UserError(f"No {'person' if p['subject'] == 'person' else 'clear subject'} found in {asset.name}", "Try subject='auto', or segment_object with a point or box.")
        job.progress(0.8, "cleaning edge colours")
        a = a * im[..., 3]
        rgba = np.dstack([foreground(im[..., :3], a), a])
        return Result(
            data={"coverage": round(float(a.mean()), 4)},
            assets=[NewAsset(save_image(np.dstack([a, a, a, np.ones_like(a)]), job.file("matte.png")), f"{asset.name} matte", "matte", same=True), NewAsset(save_image(rgba, job.file("cutout.png")), f"{asset.name} cut-out", same=True)],
            use="Put the cut-out asset on a track above any background, or give the clip a mask {type: asset, asset: <matte id>}.",
        )

    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    total = frame_total(src, a0, b0)
    eng = Matter(p["subject"], p["quality"], p["refine"], False, dl)
    cuts = Cuts(cuts_of(job, asset, a0, b0))

    def raw() -> Iterator[tuple[Any, np.ndarray, np.ndarray, bool]]:
        for f in src.frames(a0, b0, "bgra"):
            cut = cuts.push(f.t)
            if cut:
                eng.reset()
            yield f, f.img, eng(f.img, f.t), cut
            job.progress(f.i / total, f"matte {f.i + 1}/{total}")

    stats: list[tuple[float, float, float]] = []

    def out() -> Iterator[tuple[Any, np.ndarray]]:
        for f, a, flick in steady(raw(), p["stability"]):
            stats.append((f.t, float(a.mean()), flick))
            f.img = None
            yield f, soften(a, p["feather"])

    try:
        path = write_matte(job, src, "matte.mov", out(), a0, b0)
    finally:
        eng.reset()
    cov = np.array([s[1] for s in stats])
    if cov.max() < 0.002:
        raise UserError(f"No {'person' if p['subject'] == 'person' else 'subject'} found in {asset.name}", "Try subject='auto', or segment_object with a point or box.")
    return Result(
        data={"coverage": round(float(cov.mean()), 4), "empty_parts": gaps([s[0] for s in stats], cov < 0.002, 1 / src.fps), "raw_flicker": round(float(np.nanmean([s[2] for s in stats])), 4) if len(stats) > 2 else 0},
        assets=[NewAsset(path, f"{asset.name} matte", "matte", same=True)],
        use="Give the clip a mask {type: asset, asset: <matte id>} to cut the subject out (it follows the clip's source time). On an effect or grade the same mask limits it to the subject, with invert to the background. Text behind the person: op behind_subject.",
    )  # fmt: skip


def gaps(ts: list[float], bad: np.ndarray, step: float) -> list[list[float]]:
    """Runs where ``bad`` is true as [start, end] seconds."""
    out: list[list[float]] = []
    for t, x in zip(ts, bad):
        if x:
            if out and t - out[-1][1] < step * 0.6:
                out[-1][1] = t + step
            else:
                out.append([t, t + step])
    return [[round(a, 3), round(b, 3)] for a, b in out if b - a > step * 1.5]


@tool(
    "segment_object", "video,image", "Mask one object that you point at (click, box or text) and follow it through the shot",
    {
        "t": P(0.0, 0, None, "Time of the frame that the points or box refer to"),
        "points": P(None, desc="[[x, y, label], ...] in 0..1 of the frame; label 1 = on the object, 0 = not the object"),
        "box": P(None, desc="[x0, y0, x1, y1] in 0..1 around the object"),
        "text": P("", desc="Describe the object in English instead ('red car'); a box is more reliable"),
        "quality": P("best", options=["fast", "best"], desc="best re-examines a crop around the object in every frame for finer edges"),
        "feather": P(0.0, 0, 50, "Extra softness of the edge in source pixels"),
        "through_cuts": P(False, desc="Keep looking for the object after a cut"),
        **RANGE,
    },
    returns="a matte asset, a motion track of the object's centre and size, and where it was lost", category="matte", models=("sam2.1-small/vision_encoder", "sam2.1-small/mask_decoder", "sam2.1-small/memory_attention", "sam2.1-small/memory_encoder", "grounding-dino-tiny"),
)  # fmt: skip
def segment_object(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_matte import steady
    from ._vision_sam import Sam, _keep, follow, prompt_rows, sharpen
    from ._vision_util import foreground

    dl = lambda f, m: job.progress(0.02, m)
    note: dict[str, Any] = {}

    def where(img: np.ndarray) -> np.ndarray:
        box = p["box"]
        if p["text"] and not box and not p["points"]:
            from ._vision_text import find

            hits = find(img, p["text"], dl)
            if not hits:
                raise UserError(f"Could not see {p['text']!r} at {p['t']:g} s", "Look at the frame and pass a box or points instead.")
            box = hits[0]["box"]
            note.update(found=hits[:5])
        return prompt_rows(p["points"], box)

    if asset.kind == "image":
        from types import SimpleNamespace

        from ..media.images import save_image

        img, im = bgra8(asset)
        sam = Sam(dl)
        rows = where(img)
        d = sam.decode(sam.encode(img), rows)
        m = _keep(SimpleNamespace(t=0.0, pts=0), d)
        if not (m.logits() > 0).any():
            raise UserError("Nothing was found at that place", "Give a box around the object, or several points on it.")
        m.score = max(m.score, 1.0)
        m.iou = max(m.iou, 0.5)
        a = soften(sharpen(sam, img, m), p["feather"]) * im[..., 3]
        ys, xs = np.flatnonzero((a > 0.5).any(1)), np.flatnonzero((a > 0.5).any(0))
        h, w = a.shape
        return Result(
            data={"coverage": round(float(a.mean()), 4), "box": [round(float(v), 4) for v in (xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h)] if len(xs) else None, "confidence": round(float(d["iou"][0]), 3), **note},
            assets=[NewAsset(save_image(np.dstack([a, a, a, np.ones_like(a)]), job.file("matte.png")), f"{asset.name} object matte", "matte", same=True), NewAsset(save_image(np.dstack([foreground(im[..., :3], a), a]), job.file("cutout.png")), f"{asset.name} object cut-out", same=True)],
            use="Mask the clip with {type: asset, asset: <matte id>}, or place the cut-out on its own track.",
        )  # fmt: skip

    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    t = float(p["t"]) if p["t"] or not a0 else a0
    if t < a0 - 1e-3 or (b0 is not None and t >= b0) or t >= asset.duration:
        raise UserError(f"t={t:g} is outside the part to process", "t must lie between start and end.")
    src = Source(asset)
    rows = where(src.one(t, "bgra"))
    total = frame_total(src, a0, b0)
    got = follow(src, t, rows, a0, b0, p["through_cuts"], cuts_of(job, asset, a0, b0), lambda n: job.progress(0.05 + 0.45 * n / total, f"following the object, frame {n}"), dl)
    byt = {m.pts: m for m in got.masks}
    first, last = got.masks[0].t, got.masks[-1].t + 1 / src.fps
    sam = Sam()
    boxes: dict[float, tuple[float, float, float, float, float]] = {}

    def raw() -> Iterator[tuple[Any, np.ndarray, np.ndarray, bool]]:
        for f in src.frames(first, min(last, asset.duration), "bgra"):
            m = byt.get(f.pts)
            if m is None:
                yield f, f.img, np.zeros(f.img.shape[:2], np.float32), False
                continue
            if p["quality"] == "best":
                al = sharpen(sam, f.img, m)
            else:
                import cv2

                from ._vision_matte import snap

                lo = cv2.resize(m.logits(), (src.w, src.h), interpolation=cv2.INTER_CUBIC)
                al = snap((1 / (1 + np.exp(-np.clip(lo * 2.5, -30, 30)))).astype(np.float32), f.img) if m.visible else np.zeros((src.h, src.w), np.float32)
            yield f, f.img, al, False
            job.progress(0.5 + 0.5 * f.i / len(got.masks), f"mask {f.i + 1}/{len(got.masks)}")

    def out() -> Iterator[tuple[Any, np.ndarray]]:
        for f, al, _ in steady(raw(), 0.8):
            f.img = None
            measure_mask(al, f.t, boxes)
            yield f, soften(al, p["feather"])

    path = write_matte(job, src, "matte.mov", out(), 0.0 if first < 0.5 / src.fps else first, None if last >= asset.duration - 0.5 / src.fps else last)
    ts = [m.t for m in got.masks]
    lost = np.array([not m.visible or m.t not in boxes for m in got.masks])
    tr = mask_track(ts, boxes, got.ref_t, asset)
    data = {"range": [round(first, 3), round(last, 3)], "track": tr["name"] if tr else None, "confidence": round(float(np.mean([m.iou for m in got.masks if m.visible] or [0])), 3), "not_visible": gaps(ts, lost, 1 / src.fps), **note}
    if got.cut_before is not None or got.cut_after is not None:
        data["stopped_at_cut"] = [round(v, 3) for v in (got.cut_before, got.cut_after) if v is not None]
    return Result(data=data, assets=[NewAsset(path, f"{asset.name} object matte", "matte", same=True)], tracks=[tr] if tr else [], use="Mask an effect, grade or clip with {type: asset, asset: <matte id>}; make text or graphics follow the track. The matte is black outside the range.")


def measure_mask(a: np.ndarray, t: float, boxes: dict[float, tuple[float, float, float, float, float]]) -> None:
    import cv2

    h, w = a.shape
    s = cv2.resize(a, (min(w, 480), max(2, round(h * min(w, 480) / w))), interpolation=cv2.INTER_AREA)
    m = s.sum()
    if m < 4:
        return
    sh, sw = s.shape
    cx, cy = s.sum(0), s.sum(1)

    def ends(c: np.ndarray, n: int) -> tuple[float, float]:
        k = np.cumsum(c) / m
        # sub-pixel positions of the 0.5 % and 99.5 % points resist stray pixels
        return float(np.interp(0.005, k, np.arange(n) + 1.0)) / n, float(np.interp(0.995, k, np.arange(n) + 1.0)) / n

    (x0, x1), (y0, y1) = ends(cx, sw), ends(cy, sh)
    boxes[t] = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, float(m / (sw * sh)))


def mask_track(ts: list[float], boxes: dict[float, tuple[float, float, float, float, float]], ref: float, asset: Asset) -> dict[str, Any] | None:
    from ._vision_util import gauss, r3

    known = [t for t in ts if t in boxes]
    if len(known) < 1:
        return None
    v = np.array([boxes[t] for t in known])
    full = np.stack([np.interp(ts, known, v[:, k]) for k in range(5)], 1)
    full = gauss(full, 1.0)
    i = int(np.argmin(np.abs(np.array(ts) - ref)))
    return {
        "name": f"{asset.name} object", "kind": "object", "ref_t": round(ts[i], 4), "t": r3(ts), "x": r3(full[:, 0]), "y": r3(full[:, 1]), "w": r3(full[:, 2]), "h": r3(full[:, 3]),
        "scale": r3(np.sqrt(full[:, 4] / max(1e-9, full[i, 4]))), "rotation": [0.0] * len(ts),
    }  # fmt: skip


# --------------------------------------------------------------------------- tracking


@tool(
    "track", "video", "Follow a point, an object or a flat surface through a shot (for pinned text, blur, zooms, screen replacement)",
    {
        "mode": P("point", options=["point", "object", "planar"], desc="point = a detail with texture; object = anything that moves or changes shape; planar = a flat surface such as a screen, sign or wall, also returns corners"),
        "t": P(0.0, 0, None, "Time of the frame where the point or box was picked"),
        "point": P(None, desc="[x, y] in 0..1 of the frame"),
        "box": P(None, desc="[x0, y0, x1, y1] in 0..1 around the object or surface"),
        "corners": P(None, desc="Planar: the surface's corners [[x,y] x4] clockwise from top left, instead of a box"),
        "size": P(0.05, 0.01, 0.5, "Point: size of the followed patch as a share of the frame width"),
        "smooth": P(0.0, 0, 1, "Remove jitter; 0 keeps the measured path"),
        "through_cuts": P(False, desc="Keep looking after a cut"),
        "name": P("", desc="Name of the track"),
        **RANGE,
    },
    returns="a motion track with one entry per frame, and the ranges where the target was lost", category="tracking", models=("sam2.1-small/vision_encoder", "sam2.1-small/mask_decoder", "sam2.1-small/memory_attention", "sam2.1-small/memory_encoder"),
    bare="follows a place and returns where it goes",
)  # fmt: skip
def track(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_io import Source, frame_total, span
    from ._vision_track import Pose, run
    from ._vision_util import Cuts, gauss, r3

    a0, b0 = span(asset, p)
    t = float(p["t"]) if p["t"] or not a0 else a0
    if t < a0 - 1e-3 or (b0 is not None and t >= b0) or t >= asset.duration:
        raise UserError(f"t={t:g} is outside the part to process", "t must lie between start and end.")
    src = Source(asset)
    total = frame_total(src, a0, b0)
    name = p["name"] or f"{asset.name} {p['mode']}"
    for k, n in (("point", 2), ("box", 4)):
        v = p[k]
        if v is not None and (len(v) != n or min(v) < -0.01 or max(v) > 1.01):
            raise UserError(f"{k} must be {n} numbers in 0..1 of the frame, not pixels")

    if p["mode"] == "object":
        from ._vision_sam import follow, prompt_rows

        rows = prompt_rows([[*p["point"], 1]] if p["point"] else None, p["box"])
        got = follow(src, t, rows, a0, b0, p["through_cuts"], cuts_of(job, asset, a0, b0), lambda n: job.progress(n / total, f"following, frame {n}"), lambda f, m: job.progress(0.01, m))
        boxes: dict[float, tuple[float, float, float, float, float]] = {}
        for m in got.masks:
            if m.visible:
                measure_mask(1 / (1 + np.exp(-m.logits() * 2.5)), m.t, boxes)
        ts = [m.t for m in got.masks]
        lost = np.array([not m.visible or m.t not in boxes for m in got.masks])
        tr = mask_track(ts, boxes, got.ref_t, asset)
        if tr is None:
            raise UserError("The object could not be followed", "Give a box that fits it closely at time t.")
        tr["name"] = name
        if p["smooth"]:
            for k in ("x", "y", "w", "h", "scale"):
                tr[k] = r3(gauss(np.array(tr[k]), p["smooth"] * src.fps * 0.2))
        tr["lost"] = gaps(ts, lost, 1 / src.fps)
        d = {"track": name, "range": [round(ts[0], 3), round(ts[-1] + 1 / src.fps, 3)], "lost": tr["lost"], "confidence": round(float(np.mean([m.iou for m in got.masks if m.visible])), 3)}
        cut = [round(v, 3) for v in (got.cut_before, got.cut_after) if v is not None]
        return Result(data=d | ({"stopped_at_cut": cut} if cut else {}), tracks=[tr], use=USE_TRACK)

    from ._vision_track import SIDE

    planar = p["mode"] == "planar"
    W, H = src.fit(SIDE, even=False)
    if planar:
        c = p["corners"] or ([[p["box"][0], p["box"][1]], [p["box"][2], p["box"][1]], [p["box"][2], p["box"][3]], [p["box"][0], p["box"][3]]] if p["box"] else None)
        if not c or len(c) != 4:
            raise UserError("Planar tracking needs box=[x0,y0,x1,y1] or corners=[[x,y] x4] on the surface")
        quad = np.array(c, float) * [W, H]
    else:
        if p["point"] is None and p["box"] is None:
            raise UserError("Point tracking needs point=[x, y] (or a box around the detail)")
        if p["point"] is not None:
            x, y = p["point"][0] * W, p["point"][1] * H
            r = max(9.0, p["size"] * W / 2)
            quad = np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]])
        else:
            b = p["box"]
            quad = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]) * [W, H]
    import cv2

    pose = cv2.getPerspectiveTransform(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32), quad.astype(np.float32))
    pose = pose / pose[2, 2]
    n = 0

    def step() -> None:
        nonlocal n
        n += 1
        job.progress(n / total, f"tracking, frame {n}")

    it = src.frames(max(a0, t), b0, "gray", (W, H))
    first = next(it)
    probe = first.img[max(0, int(quad[:, 1].min())) : int(quad[:, 1].max()) + 1, max(0, int(quad[:, 0].min())) : int(quad[:, 0].max()) + 1]
    if probe.size < 30 or probe.std() < 2.5:
        raise UserError("There is nothing to hold on to at that place", "Pick a spot with contrast (a corner, text, an eye), or use mode='object'.")
    patience = round(src.fps * 1.5)
    cut_times = cuts_of(job, asset, a0, b0)

    def starting(at: float) -> Cuts:
        c = Cuts(cut_times)
        c.push(at)
        return c

    fwd, cut_a = run(it, first.img, pose, planar, starting(first.t), p["through_cuts"], patience, step)
    back: list[Pose] = []
    cut_b = None
    if first.t > a0 + 0.5 / src.fps:
        back, cut_b = run(src.backwards(a0, first.t, "gray", (W, H)), first.img, pose, planar, starting(first.t), p["through_cuts"], patience, step)
    poses = [*back[::-1], Pose(first.pts, first.t, pose, 1.0), *fwd]
    ts = [q.t for q in poses]
    lost = np.array([q.lost for q in poses])
    seen = np.flatnonzero(~lost)
    unit = np.array([[-1, 1, 1, -1, 0], [-1, -1, 1, 1, 0], [1, 1, 1, 1, 1.0]])
    pts = np.stack([(q.m @ unit)[:2] / (q.m @ unit)[2] for q in poses])  # frames x 2 x 5
    flat = pts.reshape(len(poses), -1)
    flat = np.stack([np.interp(np.arange(len(poses)), seen, flat[seen, k]) for k in range(flat.shape[1])], 1)  # bridge short losses
    if p["smooth"]:
        flat = gauss(flat, p["smooth"] * src.fps * 0.2)
    pts = flat.reshape(pts.shape)
    top = pts[:, :, 1] - pts[:, :, 0] + pts[:, :, 2] - pts[:, :, 3]
    side = pts[:, :, 3] - pts[:, :, 0] + pts[:, :, 2] - pts[:, :, 1]
    area = np.abs(top[:, 0] * side[:, 1] - top[:, 1] * side[:, 0]) / 4
    i0 = len(back)
    rot = np.degrees(np.unwrap(np.arctan2(top[:, 1], top[:, 0])))
    tr = {
        "name": name, "kind": p["mode"], "ref_t": round(first.t, 4), "t": r3(ts), "x": [round(float(v), 6) for v in pts[:, 0, 4] / W], "y": [round(float(v), 6) for v in pts[:, 1, 4] / H],
        "scale": r3(np.sqrt(area / area[i0])), "rotation": r3(rot - rot[i0]), "w": r3(np.hypot(*top.T) / 2 / W), "h": r3(np.hypot(*side.T) / 2 / H), "lost": gaps(ts, lost, 1 / src.fps),
    }  # fmt: skip
    if planar:
        tr["corners"] = [[[round(float(q[0, k]) / W, 6), round(float(q[1, k]) / H, 6)] for k in range(4)] for q in pts]
    d = {"track": name, "range": [round(ts[0], 3), round(ts[-1] + 1 / src.fps, 3)], "frames": len(ts), "lost": tr["lost"], "confidence": round(float(np.mean([q.conf for q in poses if not q.lost])), 3)}
    if len(seen) < 0.5 * len(poses):
        d["warning"] = "Lost for most of the range: pick another spot, a larger size, or mode='object'."
    cut = [round(v, 3) for v in (cut_b, cut_a) if v is not None]
    return Result(data=d | ({"stopped_at_cut": cut} if cut else {}), tracks=[tr], use=USE_TRACK)


USE_TRACK = "Set follow={track: <id>} on a text, image or shape clip, or track=<id> on a mask. Planar tracks also give corners for a corner-pinned replacement."


# --------------------------------------------------------------------------- faces and speakers


@tool(
    "detect_faces", "video,image", "Find faces, follow them, and recognise the same person again after a cut",
    {
        "rate": P(12.0, 1, 60, "Video: looks per second; 12 is enough to see who is talking"),
        "small_faces": P(False, desc="Search in tiles too, for crowds and distant faces (several times slower)"),
        "identify": P(True, desc="Match people across shots"),
        **RANGE,
    },
    returns="faces with ids, time ranges, boxes, landmarks, eye and mouth opening; one motion track per person", category="faces", models=("sface",),
    bare="returns where faces are; a covered face has to be found again for a crop that follows it",
)  # fmt: skip
def detect_faces(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_faces as F
    from ._vision_util import r3

    if asset.kind == "image":
        from ._vision_util import shrink

        img, _ = bgra8(asset)
        img = np.ascontiguousarray(shrink(img, 4096))
        h, w = img.shape[:2]
        out = []
        for i, f in enumerate(F.look(img, p["small_faces"] or max(w, h) > 2600)):
            s = F.measure(f, 0.0, w, h)
            out.append({"id": f"face{i + 1}", "box": s.box, "confidence": s.conf, "quality": s.quality, "yaw": s.yaw, "pitch": s.pitch, "roll": s.roll, "eyes_open": s.eyes, "mouth_open": s.mouth, "landmarks": s.marks})
        out = r3(out)
        return Result(data={"faces": [{k: v for k, v in f.items() if k != "landmarks"} for f in out[:40]], "count": len(out)}, sidecar={"faces": out}, use="Boxes are [x0, y0, x1, y1] in 0..1 of the picture.")

    from ._vision_io import Source, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    stop = b0 if b0 is not None else asset.duration
    tr, times, cuts = F.scan(src, a0, b0, p["rate"], p["small_faces"], p["identify"], cuts_of(job, asset, a0, b0), lambda t: job.progress((t - a0) / max(0.01, stop - a0), f"faces at {t:.1f} s"), lambda f, m: job.progress(0.01, m))
    F.name_people(tr)
    who = F.people(tr)
    side = F.dump(who, times, cuts, min(p["rate"], src.fps))
    side["whole"] = a0 == 0 and b0 is None
    tracks = [F.motion_track(f"{fid} in {asset.name}", parts, src) for fid, parts in list(who.items())[:20]]
    brief = []
    for f in side["faces"][:20]:
        b = np.array([s["box"] for s in f["samples"]])
        brief.append({"id": f["id"], "ranges": [[round(x, 2), round(y, 2)] for x, y in f["segments"]][:12], "typical_box": r3(np.median(b, 0)), "height": round(float(np.median(b[:, 3] - b[:, 1])), 3), "talking": round(float(np.mean([s["talk"] for s in f["samples"]])), 3)})
    return Result(data={"people": len(side["faces"]), "faces": brief}, sidecar=side, tracks=tracks, use="Follow a face track with a mask for privacy blur, or with text. reframe_path and active_speaker reuse this analysis.")


@tool("active_speaker", "video", "Who on screen is talking, when: mouth movement matched with the sound (and speaker labels from the transcript)", {"rate": P(12.0, 6, 60, "Looks per second")}, returns="ranges with the id of the speaking face", category="faces", models=("sface",), bare="measures lips, returns times")
def active_speaker(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_faces as F
    from ._vision_reframe import speakers

    side = F.scanned(job, asset, lambda t: job.progress(0.95 * t / max(0.1, asset.duration), f"faces at {t:.1f} s"), p["rate"])
    if not side["faces"]:
        raise UserError(f"No faces found in {asset.name}")
    r, voices = speakers(side, asset, job.transcript)
    total: dict[str, float] = {}
    for q in r:
        k = q["face"] or "off screen"
        total[k] = round(total.get(k, 0) + q["end"] - q["start"], 2)
    data: dict[str, Any] = {"ranges": r[:80], "count": len(r), "seconds": total}
    odd = [q for q in r if q["face"] and q.get("voice") in voices and voices[q["voice"]]["face"] != q["face"]]
    if voices:
        data["voices"] = voices
    if odd:
        data["label_conflicts"] = [{"start": q["start"], "end": q["end"], "voice": q["voice"], "face": q["face"]} for q in odd[:20]]
        data["note"] = "In label_conflicts the lips on screen disagree with the transcript's speaker label; the label is probably wrong there."
    use = "Cut or punch in to the face that talks; reframe_path(subject='speaker') does it for a new frame shape. Below a confidence of about 0.6, look at the frames first."
    if not voices:
        use += " A transcript with speakers (media_transcribe with diarize=true) makes this more reliable."
    return Result(data=data, sidecar={"v": 2, "ranges": r, "voices": voices, "faces": [f["id"] for f in side["faces"]]}, use=use)


@tool(
    "reframe_path", "video", "Plan a crop that follows the subject for another frame shape: rests, glides when needed, jumps on cuts",
    {
        "aspect": P("9:16", desc="Target shape as W:H, e.g. 9:16, 1:1, 4:5, 1080:1920"),
        "subject": P("auto", desc="auto, face, speaker, saliency, or a face id from detect_faces such as face2"),
        "track": P(None, desc="Follow a motion track instead: a track id, or {t:[...], x:[...], y:[...]}"),
        "smoothness": P(0.6, 0, 1, "Higher moves less and slower"),
        "dead_zone": P(0.11, 0, 0.5, "How far the subject may leave the centre before the camera moves, as a share of the crop width"),
        "max_speed": P(0.45, 0.05, 3, "Fastest glide in crop widths per second"),
        "zoom": P(1.0, 0, 3, "Extra closeness; 1 = the largest crop that fits, 0 = closer when faces are small"),
        "cuts": P("auto", options=["auto", "none"], desc="auto finds the cuts of the footage"),
    },
    returns="keyframes [t, x_center, y_center, zoom] in 0..1 of the source; the reframe operation applies them", category="faces", models=("sface",),
    bare="returns where to crop; a covered face still has to be kept in the frame",
)  # fmt: skip
def reframe_path(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_faces as F
    from ._vision_reframe import plan, speakers
    from ._vision_util import gauss

    try:
        aw, ah = (float(v) for v in str(p["aspect"]).replace("x", ":").split(":"))
        ratio = aw / ah
    except (ValueError, ZeroDivisionError):
        raise UserError(f"Aspect {p['aspect']!r} is not W:H", "For example 9:16, 1:1 or 4:5.") from None
    sr = asset.width / asset.height
    cw, ch = min(1.0, ratio / sr), min(1.0, sr / ratio)  # crop size in 0..1 of the source
    subject = str(p["subject"])
    shots = [(0.0, asset.duration)] if p["cuts"] == "none" else shots_of(job, asset)
    tr = p["track"]
    if isinstance(tr, dict) and not tr.get("t"):
        raise UserError("track needs lists t, x and y")
    side: dict[str, Any] = {"faces": [], "times": [], "cuts": []}
    if tr is None and subject != "saliency":
        side = F.scanned(job, asset, lambda t: job.progress(0.8 * t / max(0.1, asset.duration), f"faces at {t:.1f} s"))
        if subject.startswith("face") and subject != "face" and subject not in [f["id"] for f in side["faces"]]:
            raise UserError(f"No {subject} in {asset.name}", f"Faces: {', '.join(f['id'] for f in side['faces']) or 'none'}")
        if subject in ("face", "speaker") and not side["faces"]:
            raise UserError(f"No faces found in {asset.name}", "Use subject='saliency' or track=...")
    who = {f["id"]: {round(s["t"], 4): s for s in f["samples"]} for f in side["faces"]}
    talk = speakers(side, asset, job.transcript)[0] if subject in ("auto", "speaker") and len(who) > 1 else []
    keys: list[list[Any]] = []
    info = []
    followed: list[tuple[float, float, str]] = []
    calm = 0.35 + 2.2 * p["smoothness"]

    for si, (a, b) in enumerate(shots):
        parts, how = subjects(job, asset, side, who, talk, tr, subject, a, b, cw)
        for n, (t0, t1, t, x, y, size, most) in enumerate(parts):
            z = float(p["zoom"])
            if z <= 0:
                z = float(np.clip(0.2 * ch / max(1e-3, np.median(size)), 1.0, 1.7)) if np.median(size) > 0 else 1.0
            z = max(1.0, min(z, most))
            w, h = cw / z, ch / z
            x = np.clip(gauss(x, 0.12 / max(1e-3, float(np.median(np.diff(t))) if len(t) > 1 else 1)), w / 2, 1 - w / 2)
            y = np.clip(gauss(y, 0.2 / max(1e-3, float(np.median(np.diff(t))) if len(t) > 1 else 1)), h / 2, 1 - h / 2)
            wide = w <= h * 1.0001 or w < 0.999 and (1 - w) >= (1 - h)
            main, other, crop = (x, y, w) if wide else (y, x, h)
            path = plan(t, main, np.ones(len(t)), max(0.01, p["dead_zone"] * crop), p["max_speed"] * crop, calm)
            med = float(np.median(other))
            seg = []
            for q, v in path:
                o = float(np.interp(q, t, gauss(other, 8))) if len(path) > 1 and (h if wide else w) < 0.95 else med
                seg.append([round(q, 3), round(v if wide else o, 4), round(o if wide else v, 4), round(z, 3)])
            seg[0][0] = round(t0, 3)
            if len(keys):
                last = keys[-1]
                if len(last) == 4:
                    last.append("cut")
            keys += seg
            names = (how if isinstance(how, str) else how[n]).split(" + ")
            followed += [(t0, t1, k) for k in names if k in who]
            info.append({"shot": si, "start": round(t0, 2), "end": round(t1, 2), "follows": how if isinstance(how, str) else how[n], "moves": sum(1 for u, v in zip(seg, seg[1:]) if u[1:3] != v[1:3])})
        job.progress(0.8 + 0.2 * (si + 1) / len(shots), "planning the camera")
    kept = coverage(keys, who, followed, cw, ch)
    data = {"keyframes": keys[:120], "count": len(keys), "crop": [round(cw, 4), round(ch, 4)], "shots": info[:40]}
    if kept is not None:
        data["faces_inside"] = kept
    return Result(data=data, sidecar={"aspect": p["aspect"], "keyframes": keys, "crop": [cw, ch], "shots": info}, use="Resize the sequence to the new shape, then run the edit op reframe on the clips.")


def subjects(job: Job, asset: Asset, side: dict[str, Any], who: dict[str, dict[float, Any]], talk: list[dict[str, Any]], tr: Any, subject: str, a: float, b: float, cw: float) -> tuple[list[tuple[Any, ...]], Any]:
    """What to follow between two cuts: parts of (start, end, times, x, y, face height, closest zoom that keeps everyone in)."""
    if tr is not None:
        t = np.arange(a, b, 0.1)
        return [(a, b, t, np.interp(t, tr["t"], tr["x"]), np.interp(t, tr["t"], tr["y"]), np.zeros(len(t)), 9.0)], "track"
    ts = np.array([t for t in side["times"] if a - 1e-3 <= t < b - 1e-3])
    here = {k: [round(t, 4) for t in ts if round(t, 4) in v] for k, v in who.items()}
    here = {k: v for k, v in here.items() if len(v) >= max(2, 0.25 * len(ts))}

    def path(ids: list[str], t0: float, t1: float, most: float = 9.0) -> tuple[Any, ...] | None:
        t = np.array([q for q in ts if t0 - 1e-3 <= q < t1 - 1e-3])
        cols = []
        for k in ids:
            at = [q for q in here.get(k, []) if t0 - 0.5 <= q <= t1 + 0.5]
            if not at:
                continue
            s = [who[k][q] for q in at]
            bx = np.array([q["box"] for q in s])
            lead = np.array([np.clip(q["yaw"], -0.8, 0.8) for q in s]) * 0.07 * cw  # leave room in the direction of the look
            cols.append([np.interp(t, at, (bx[:, 0] + bx[:, 2]) / 2 + (lead if len(ids) == 1 else 0)), np.interp(t, at, (bx[:, 1] + bx[:, 3]) / 2 + 0.12 * (bx[:, 3] - bx[:, 1])), np.interp(t, at, bx[:, 3] - bx[:, 1])])
        if not cols or len(t) < 1:
            return None
        c = np.array(cols)
        mid = (c[:, 0].min(0) + c[:, 0].max(0)) / 2 if len(ids) > 1 else c[0, 0]
        return t0, t1, t, mid, c[:, 1].mean(0), c[:, 2].max(0), most

    if subject.startswith("face") and subject != "face":
        got = path([subject], a, b) if subject in here else None
        if got:
            return [got], subject
    elif here and subject != "saliency":
        size = {k: float(np.median([(who[k][q]["box"][3] - who[k][q]["box"][1]) for q in v])) * len(v) / len(ts) for k, v in here.items()}
        big = max(size.values())
        main = [k for k in here if size[k] > 0.45 * big]
        if len(main) > 1:
            # everyone fits: keep the group together
            lo = min(np.quantile([who[k][q]["box"][0] for q in here[k]], 0.1) for k in main)
            hi = max(np.quantile([who[k][q]["box"][2] for q in here[k]], 0.9) for k in main)
            if hi - lo < 0.92 * cw:
                got = path(main, a, b, 0.92 * cw / max(1e-3, hi - lo))
                if got:
                    return [got], " + ".join(main)
            said = [q for q in talk if q["face"] in here and q["end"] > a and q["start"] < b and q["end"] - q["start"] > 0.5 and q["confidence"] >= 0.45]
            if said:
                turns: list[list[Any]] = []
                for q in said:
                    if turns and turns[-1][0] == q["face"]:
                        continue
                    if turns and q["start"] - turns[-1][1] < 1.2:
                        continue
                    turns.append([q["face"], max(a, q["start"]) if turns else a])
                parts, names = [], []
                for i, (k, t0) in enumerate(turns):
                    got = path([k], t0, turns[i + 1][1] if i + 1 < len(turns) else b)
                    if got:
                        parts.append(got)
                        names.append(k)
                if parts:
                    return parts, names
        best = max(size, key=lambda k: size[k])
        got = path([best], a, b)
        if got:
            return [got], best
    t, x, y = attention_path(job, asset, a, b)
    return [(a, b, t, x, y, np.zeros(len(t)), 9.0)], "saliency"


def attention_path(job: Job, asset: Asset, a: float, b: float, every: float = 0.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the eye goes over time: people first, then the attention map."""
    from ._vision_apple import apple
    from ._vision_io import Source

    src = Source(asset)
    ts, xs, ys = [], [], []
    for f in src.frames(a, None if b >= asset.duration - 1e-3 else b, "bgra", src.fit(640), every):
        job.progress(0.8, "looking for the subject")
        r = apple().call("vision", img=f.img, do=["attention", "humans"])
        hum = [q["box"] for q in r["humans"] if q["conf"] > 0.5]
        if hum:
            q = max(hum, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
            x, y = (q[0] + q[2]) / 2, q[1] + 0.35 * (q[3] - q[1])
        else:
            x, y = focus(r["attention"]["map"])
        ts.append(f.t)
        xs.append(x)
        ys.append(y)
    t = np.array(ts)
    if len(t) > 4:
        from scipy.ndimage import median_filter

        return t, median_filter(np.array(xs), 5, mode="nearest"), median_filter(np.array(ys), 5, mode="nearest")
    return t, np.full(len(t), np.median(xs)), np.full(len(t), np.median(ys))


def focus(m: np.ndarray) -> tuple[float, float]:
    """Centre of the strongest area of an attention map."""
    import cv2

    s = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(m.shape) / 22)
    w = np.clip(s - 0.55 * s.max(), 0, None)
    if w.sum() <= 0:
        return 0.5, 0.5
    h, n = s.shape
    return float((w.sum(0) * (np.arange(n) + 0.5)).sum() / w.sum() / n), float((w.sum(1) * (np.arange(h) + 0.5)).sum() / w.sum() / h)


def coverage(keys: list[list[Any]], who: dict[str, dict[float, Any]], followed: list[tuple[float, float, str]], cw: float, ch: float) -> float | None:
    """Share of the samples in which a followed face is well inside the crop."""
    from ._vision_reframe import camera

    got = [(t, s["box"]) for a, b, k in followed for t, s in who[k].items() if a <= t < b]
    if not got:
        return None
    t = np.array([q[0] for q in got])
    c = camera(t, keys)
    b = np.array([q[1] for q in got])
    w, h = cw / c[:, 2], ch / c[:, 2]
    x0, y0 = np.clip(c[:, 0] - w / 2, 0, 1 - w), np.clip(c[:, 1] - h / 2, 0, 1 - h)
    mx = (b[:, 0] + b[:, 2]) / 2
    ok = (mx > x0 + 0.1 * w) & (mx < x0 + 0.9 * w) & (b[:, 1] > y0 - 0.05) & (b[:, 3] < y0 + h + 0.05)
    return round(float(ok.mean()), 3)


# --------------------------------------------------------------------------- parts of the face

PARTS: dict[str, tuple[int, ...]] = {
    "skin": (1, 7, 8, 10, 14), "face": (1, 2, 3, 4, 5, 6, 10, 11, 12, 13), "eyes": (4, 5), "brows": (2, 3), "lips": (12, 13), "mouth": (11,), "teeth": (11,), "nose": (10,), "ears": (7, 8), "neck": (14,), "hair": (17,), "glasses": (6,),
}  # fmt: skip


def parse_face(img: np.ndarray, box: list[float], roll: float) -> tuple[np.ndarray, np.ndarray]:
    """Label map (512 x 512) of an upright crop around a face, and the matrix from picture pixels to that crop."""
    import cv2

    from . import _vision_models as M
    from ._vision_apple import coreml

    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
    size = max((box[2] - box[0]) * w, (box[3] - box[1]) * h)
    # Vision boxes run from brows to chin; the model wants the head with hair and some neck
    m = cv2.getRotationMatrix2D((cx, cy - 0.06 * size), -np.degrees(roll), 512 / (size * 1.95))
    m[:, 2] += 256 - np.array([cx, cy - 0.06 * size])
    crop = cv2.warpAffine(img, m, (512, 512), flags=cv2.INTER_AREA if size > 262 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    lab = coreml(M.package("face-parsing"), "cpu").run(input=crop)["argmax_out"][0]
    return lab.astype(np.uint8), m


def part_mask(img: np.ndarray, faces: list[dict[str, Any]], part: str, parsed: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    import cv2

    from ._vision_matte import snap

    h, w = img.shape[:2]
    out = np.zeros((h, w), np.float32)
    for f, (lab, m) in zip(faces, parsed):
        one = np.isin(lab, PARTS[part]).astype(np.float32)
        if part == "teeth":
            crop = cv2.warpAffine(img, m, (512, 512), flags=cv2.INTER_AREA)[..., :3].astype(np.float32)
            v, s = crop.max(-1), 1 - crop.min(-1) / (crop.max(-1) + 1e-3)
            inside = one > 0
            if inside.sum() > 20:
                bright = np.clip((v - np.percentile(v[inside], 40)) / 30, 0, 1) * np.clip((0.5 - s) / 0.2, 0, 1)
                one = one * bright
        elif part in ("eyes", "lips", "brows", "mouth") and f.get("marks"):
            # outlines from the landmarks fill what the coarse labels miss on small features
            poly = np.zeros((512, 512), np.uint8)
            for k in {"eyes": ("left_eye", "right_eye"), "lips": ("outer_lips",), "brows": (), "mouth": ("inner_lips",)}[part]:
                q = np.array(f["marks"].get(k) or [], float).reshape(-1, 2) * [w, h]
                if len(q) > 3:
                    cv2.fillPoly(poly, [cv2.convexHull((q @ m[:, :2].T + m[:, 2]).astype(np.int32))], 1)
            if poly.any():
                if one.any():
                    one = one * cv2.dilate(poly, np.ones((15, 15), np.uint8))
                if part == "eyes" or not one.any():
                    one = np.maximum(one, poly)
        one = cv2.GaussianBlur(one, (0, 0), 1.6)
        full = cv2.warpAffine(one, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        out = np.maximum(out, full)
    return snap(out, img, 0.8 if part in ("skin", "hair", "face", "neck") else 0.4).clip(0, 1)


@tool(
    "face_parts", "image,video", "Mattes of skin, eyes, lips, teeth, hair and more, for retouching only that part",
    {"parts": P(["skin"], desc=f"Any of {', '.join(PARTS)}"), "faces": P(4, 1, 20, "At most this many faces, largest first"), **RANGE},
    returns="one matte asset per part", category="matte", models=("face-parsing",),
)  # fmt: skip
def face_parts(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_faces as F
    from . import _vision_models as M

    parts = [p["parts"]] if isinstance(p["parts"], str) else list(p["parts"])
    bad = [q for q in parts if q not in PARTS]
    if bad or not parts:
        raise UserError(f"Unknown face part {bad[0] if bad else ''!r}", f"Parts: {', '.join(PARTS)}")
    M.package("face-parsing", lambda f, m: job.progress(0.01, m))
    use = "Use a matte as an asset mask on a blur, colour or sharpen effect so only that part changes."
    if asset.kind == "image":
        from ..media.images import save_image
        from ._vision_util import shrink

        img, _ = bgra8(asset)
        fs = F.look(np.ascontiguousarray(shrink(img, 4096)), max(img.shape) > 2600)[: int(p["faces"])]
        if not fs:
            raise UserError(f"No face found in {asset.name}")
        parsed = [parse_face(img, f["box"], f["roll"]) for f in fs]
        assets, cover = [], {}
        for q in parts:
            a = part_mask(img, fs, q, parsed)
            cover[q] = round(float(a.mean()), 5)
            if a.max() > 0.3:
                assets.append(NewAsset(save_image(np.dstack([a, a, a, np.ones_like(a)]), job.file(f"{q}.png")), f"{asset.name} {q}", "matte", same=True))
        if not assets:
            raise UserError(f"No {' or '.join(parts)} visible on the faces in {asset.name}")
        return Result(data={"faces": len(fs), "coverage": cover}, assets=assets, use=use)

    from ._vision_io import Source, frame_total, span
    from ._vision_matte import steady
    from ._vision_util import Cuts

    a0, b0 = span(asset, p)
    src = Source(asset)
    total = frame_total(src, a0, b0) * len(parts)
    assets, found, n = [], 0, 0
    for q in parts:

        def raw(q: str = q) -> Iterator[tuple[Any, np.ndarray, np.ndarray, bool]]:
            nonlocal found, n
            cuts = Cuts(cuts_of(job, asset, a0, b0))
            for f in src.frames(a0, b0, "bgra"):
                fs = F.look(f.img)[: int(p["faces"])]
                found += bool(fs)
                n += 1
                yield f, f.img, part_mask(f.img, fs, q, [parse_face(f.img, s["box"], s["roll"]) for s in fs]) if fs else np.zeros(f.img.shape[:2], np.float32), cuts.push(f.t)
                job.progress(n / total, f"{q}: frame {f.i + 1}")

        path = write_matte(job, src, f"{q}.mov", ((f, a) for f, a, _ in steady(raw(), 0.9)), a0, b0)
        assets.append(NewAsset(path, f"{asset.name} {q}", "matte", same=True))
    if not found:
        raise UserError(f"No face found in {asset.name}")
    return Result(data={"frames_with_faces": round(found / max(1, n), 3)}, assets=assets, use=use)


# --------------------------------------------------------------------------- depth


@tool(
    "depth", "video,image", "Depth map (white = near) for fog, lens blur, parallax and text behind things",
    {"stability": P(1.0, 0, 1, "Flicker removal for video"), **RANGE},
    returns="a depth asset with the picture's size and timing", category="matte", models=("depth-anything-v2-small",),
)  # fmt: skip
def depth(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_depth as D

    use = "Use it as the depth input of lens blur, fog and parallax effects, or as an asset mask with low/high to pick a distance."
    dl = lambda f, m: job.progress(0.01, m)
    if asset.kind == "image":
        import cv2

        img, _ = bgra8(asset)
        job.progress(0.2, "estimating depth")
        d = D.Depth(dl)(img)
        d = d + (cv2.flip(D.Depth()(cv2.flip(img, 1)), 1) - d) / 2  # the average with the mirrored picture has fewer errors
        a = D.finish(d, img, float(np.percentile(d, 0.5)), float(np.percentile(d, 99.5)))
        path = job.file("depth.png")
        cv2.imwrite(path, (a * 65535 + 0.5).astype(np.uint16))
        return Result(data={"near_share": round(float((a > 0.6).mean()), 3)}, assets=[NewAsset(path, f"{asset.name} depth", "depth", same=True)], use=use)

    from ._vision_io import Source, frame_total, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    total = frame_total(src, a0, b0)
    maps: list[bytes] = []
    shots: list[int] = []
    for f, b, new in D.video(src.frames(a0, b0, "bgra", (D.DW, D.DH)), p["stability"], cuts_of(job, asset, a0, b0), dl):
        if new:
            shots.append(len(maps))
        maps.append(b)
        job.progress(0.6 * f.i / total, f"depth {f.i + 1}/{total}")
    limits: list[tuple[float, float]] = []
    for i, s in enumerate(shots):
        e = shots[i + 1] if i + 1 < len(shots) else len(maps)
        some = np.stack([D.unpack(maps[k])[::4, ::4] for k in np.linspace(s, e - 1, min(24, e - s)).astype(int)])
        limits += [(float(np.percentile(some, 0.5)), float(np.percentile(some, 99.7)))] * (e - s)

    def out() -> Iterator[tuple[Any, np.ndarray]]:
        for f in src.frames(a0, b0, "bgra"):
            d = D.finish(D.unpack(maps[f.i]), f.img, *limits[f.i])
            f.img = None
            yield f, d
            job.progress(0.6 + 0.4 * f.i / total, f"writing {f.i + 1}/{total}")

    path = write_matte(job, src, "depth.mov", out(), a0, b0)
    return Result(data={"frames": len(maps), "shots": len(shots)}, assets=[NewAsset(path, f"{asset.name} depth", "depth", same=True)], use=use)


# --------------------------------------------------------------------------- looking at footage


@tool("saliency", "video,image", "Where the eye goes: best focus point and area per shot, for zooms, crops and thumbnails", returns="focus point and box per shot in 0..1", category="analysis")
def saliency(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_apple import apple
    from ._vision_util import r3, resize, shrink

    def one(img: np.ndarray) -> tuple[np.ndarray, list[Any]]:
        r = apple().call("vision", img=img, do=["attention", "objects"])
        return resize(r["attention"]["map"].astype(np.float32), 64, 64), r["objects"]["boxes"]

    def read(maps: list[np.ndarray], objs: list[Any]) -> dict[str, Any]:
        m = np.mean(maps, 0)
        x, y = focus(m)
        hot = m > 0.35 * m.max()
        ys, xs = np.flatnonzero(hot.any(1)), np.flatnonzero(hot.any(0))
        return r3({"focus": [x, y], "box": [xs[0] / 64, ys[0] / 64, (xs[-1] + 1) / 64, (ys[-1] + 1) / 64], "spread": float(hot.mean()), "objects": objs[:4]})

    if asset.kind == "image":
        img, _ = bgra8(asset)
        m, o = one(np.ascontiguousarray(shrink(img, 1280)))
        d = read([m], o)
        return Result(data=d, sidecar={"image": d}, use="Zoom towards focus, and keep box inside any crop.")
    from ._vision_io import Source

    src = Source(asset)
    shots = shots_of(job, asset)
    out = []
    for i, (a, b) in enumerate(shots):
        ts = np.linspace(a, b, min(6, max(1, int((b - a) * 1.5))) + 2)[1:-1]
        got = [one(src.one(float(t), "bgra", src.fit(960))) for t in ts]
        out.append({"start": round(a, 3), "end": round(b, 3), **read([g[0] for g in got], got[len(got) // 2][1])})
        job.progress((i + 1) / len(shots), f"shot {i + 1}/{len(shots)}")
    return Result(data={"shots": out[:60]}, sidecar={"shots": out}, use="Zoom towards focus, and keep box inside any crop.")


@tool(
    "best_frames", "video", "Rank frames for a thumbnail or cover: sharp, well exposed, eyes open, pleasing",
    {"count": P(6, 1, 30), "every": P(0.4, 0.1, 10, "Seconds between looks"), "faces": P(True, desc="Prefer frames with a clear face"), "save": P(0, 0, 12, "Also save this many frames as pictures"), **RANGE},
    returns="times with scores and reasons", category="analysis",
)  # fmt: skip
def best_frames(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _vision_faces as F
    from ._vision_apple import apple
    from ._vision_io import Source, span
    from ._vision_look import sharpness
    from ._vision_util import Cuts, gray, shrink

    a0, b0 = span(asset, p)
    src = Source(asset)
    stop = b0 if b0 is not None else asset.duration
    size = src.fit(1280)
    every = max(float(p["every"]), (stop - a0) / 1500)
    rows: list[dict[str, Any]] = []
    cuts, shot = Cuts(cuts_of(job, asset, a0, b0)), 0
    for f in src.frames(a0, b0, "bgra", size, every):
        shot += cuts.push(f.t)
        r = apple().call("vision", img=f.img, do=["aesthetics", "faces"] if p["faces"] else ["aesthetics"])
        g = gray(f.img)
        lum = g.mean() / 255
        fs = [F.measure(q, f.t, *size) for q in r.get("faces", [])]
        row: dict[str, Any] = {"t": round(f.t, 3), "shot": shot, "sharp": sharpness(g), "look": r["aesthetics"]["score"], "exposure": float(1 - min(1, abs(lum - 0.45) / 0.45) ** 2), "contrast": float(min(1, g.std() / 64))}
        if fs:
            q = max(fs, key=lambda s: (s.box[3] - s.box[1]) * s.conf)
            x0, y0, x1, y1 = (int(max(0, v) * n) for v, n in zip(q.box, (*size, *size)))
            face = g[y0:y1, x0:x1]
            row |= {"face": q.box[3] - q.box[1], "eyes": q.eyes, "yaw": abs(q.yaw), "quality": q.quality, "face_sharp": sharpness(face) if min(face.shape) > 60 else row["sharp"]}
        rows.append(row)
        job.progress((f.t - a0) / max(0.01, stop - a0), f"looking at {f.t:.1f} s")
    ref = np.quantile([r["sharp"] for r in rows], 0.9) + 1e-6
    for r in rows:
        s = 1.1 * min(1.0, r["sharp"] / ref) + 1.0 * r["look"] + 0.5 * r["exposure"] + 0.3 * r["contrast"]
        why = []
        if "face" in r:
            opened = float(np.clip((r["eyes"] - 0.14) / 0.14, 0, 1))
            s += 0.5 * min(1.0, r["face"] / 0.25) + 0.7 * opened * (1 - min(1, r["yaw"] / 1.2)) + 0.6 * r["quality"] + 0.3 * min(1.0, r["face_sharp"] / ref) - 0.35
            why.append(f"{'clear' if r['quality'] > 0.4 else 'visible'} face" + (", eyes open" if opened > 0.6 else ", eyes closed" if opened < 0.2 else ""))
        elif p["faces"]:
            s -= 0.1
        if r["sharp"] > 0.85 * ref:
            why.append("sharp")
        elif r["sharp"] < 0.5 * ref:
            why.append("soft")
        if r["look"] > 0.5:
            why.append("pleasing composition")
        r["score"], r["why"] = round(float(s), 3), ", ".join(why)
    best: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda q: -q["score"]):
        same = [b for b in best if b["shot"] == r["shot"]]
        if any(abs(b["t"] - r["t"]) < 0.9 for b in best) or len(same) >= max(1, p["count"] // 3):
            continue
        best.append(r)
        if len(best) >= p["count"]:
            break
    # the sharpest neighbour within a few frames
    for r in best:
        near = [(sharpness(gray(shrink(f.img, 960))), f.t) for f in src.frames(max(0, r["t"] - 2.5 / src.fps), min(asset.duration, r["t"] + 3.5 / src.fps), "bgr24", size)]
        top = max(near)
        if top[0] > 1.06 * r["sharp"] and not any(b < r["t"] < top[1] or top[1] < b < r["t"] for b in cuts_near(rows, r)):
            r["t"] = round(top[1], 3)
    out = [{"t": r["t"], "score": r["score"], "why": r["why"]} for r in best]
    assets = []
    if p["save"]:
        from ..media.images import save_image

        for i, r in enumerate(out[: int(p["save"])]):
            im = src.one(r["t"], "rgb24").astype(np.float32) / 255
            assets.append(NewAsset(save_image(np.dstack([im, np.ones(im.shape[:2], np.float32)]), job.file(f"frame{i + 1}.png")), f"{asset.name} at {r['t']:.2f}s", at=float(r["t"])))
    return Result(data={"frames": out}, sidecar={"frames": out}, assets=assets, use="View the first few, then use one as the picture of a thumbnail or freeze it on the timeline.")


def cuts_near(rows: list[dict[str, Any]], r: dict[str, Any]) -> list[float]:
    """Midpoints between looked-at frames of different shots around ``r``."""
    return [(a["t"] + b["t"]) / 2 for a, b in zip(rows, rows[1:]) if a["shot"] != b["shot"] and abs(a["t"] - r["t"]) < 1]


@tool(
    "describe_shots", "video", "List the shots with framing, camera movement, colours, faces and content, to choose footage without watching it",
    {"colors": P(4, 1, 8, "Dominant colours per shot"), "labels": P(True, desc="Content labels such as people, outdoor, food")},
    returns="one line per shot", category="analysis",
)  # fmt: skip
def describe_shots(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_apple import apple
    from ._vision_io import Source
    from ._vision_look import camera_words, movement, oklab, palette, sharpness, shot_size
    from ._vision_util import gray, shrink

    src = Source(asset)
    shots = shots_of(job, asset)
    size = src.fit(1280)
    out = []
    for i, (a, b) in enumerate(shots):
        n = int(np.clip((b - a) * 1.2, 1, 7))
        ts = [a + (b - a) * (k + 0.5) / n for k in range(n)]
        small, ms, faces, sharp, bodies, looks = [], [], [], [], [], []
        labels: dict[str, float] = {}
        gap = max(2, round(src.fps / 8))
        for t in ts:
            two: list[Any] = list(src.frames(max(a, t), min(b, t + (gap + 0.6) / src.fps) if b < asset.duration - 0.01 or t + 1 < b else None, "bgra", size, 0.0)) if b - a > 3 / src.fps else [None]
            img = two[0].img if two[0] is not None else src.one(t, "bgra", size)
            if len(two) > 1:
                then: Any = two[min(gap, len(two) - 1)]
                m = movement(img, then.img, then.t - max(a, t) if two[0] is None else then.t - two[0].t)
                if m and m["agree"] > 0.3:
                    ms.append(m)
            r = apple().call("vision", img=img, do=["faces", "humans", "aesthetics", *(["classify"] if p["labels"] else [])])
            faces.append([f["box"][3] - f["box"][1] for f in r["faces"]])
            bodies.append([q["box"][3] - q["box"][1] for q in r["humans"]])
            looks.append(r["aesthetics"]["score"])
            for k, c in r.get("classes", []):
                labels[k] = labels.get(k, 0) + c / n
            sharp.append(sharpness(gray(img)))
            small.append(shrink(img[..., :3], 160))
        px = np.concatenate([s.reshape(-1, 3) for s in small])
        lab = oklab(px)
        big = float(np.median([max(f) if f else 0 for f in faces]))
        d = {
            "shot": i, "start": round(a, 3), "end": round(b, 3), "size": shot_size(big, float(np.median([max(q) if q else 0 for q in bodies]))), **camera_words(ms), "faces": int(np.median([len(f) for f in faces])),
            "colors": [q["color"] for q in palette(px, p["colors"])], "brightness": round(float(lab[:, 0].mean()), 2), "contrast": round(float(lab[:, 0].std()), 2), "saturation": round(float(np.hypot(lab[:, 1], lab[:, 2]).mean()), 3),
            "sharpness": round(float(np.median(sharp)), 2), "look": round(float(np.mean(looks)), 2),
        }  # fmt: skip
        if p["labels"]:
            d["labels"] = [k for k, c in sorted(labels.items(), key=lambda q: -q[1]) if c > 0.25][:7]
        out.append(d)
        job.progress((i + 1) / len(shots), f"shot {i + 1}/{len(shots)}")
    return Result(data={"shots": out[:80], "count": len(out)}, sidecar={"shots": out}, use="Add the shots you want with src_in = start and duration = end - start.")


@tool("color_stats", "image,video", "Colour statistics per shot in OKLab, the numbers needed to match two shots", {"samples": P(5, 1, 20, "Video: frames looked at per shot")}, returns="mean, deviation, covariance, tone percentiles and neutral point per shot", category="analysis")
def color_stats(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_look import stats
    from ._vision_util import r3, shrink

    brief = lambda d: {k: d[k] for k in ("oklab_mean", "oklab_std", "chroma_mean", "neutral", "clipped")}
    if asset.kind == "image":
        img, im = bgra8(asset)
        px = shrink(img[..., :3], 512).reshape(-1, 3)
        keep = shrink(im[..., 3], 512).ravel() > 0.5
        d = r3(stats(px[keep] if keep.sum() > 100 else px))
        return Result(data=brief(d), sidecar={"image": d})
    from ._vision_io import Source

    src = Source(asset)
    shots = shots_of(job, asset)
    out = []
    for i, (a, b) in enumerate(shots):
        n = int(p["samples"])
        px = np.concatenate([src.one(a + (b - a) * (k + 0.5) / n, "bgr24", src.fit(384)).reshape(-1, 3) for k in range(n)])
        out.append({"start": round(a, 3), "end": round(b, 3), **r3(stats(px))})
        job.progress((i + 1) / len(shots), f"shot {i + 1}/{len(shots)}")
    return Result(data={"shots": [{"start": d["start"], "end": d["end"], **brief(d)} for d in out[:40]]}, sidecar={"shots": out})


# --------------------------------------------------------------------------- search by words


@tool("index_visual", "video", "Prepare footage for search by description", {"every": P(0.5, 0.1, 10, "Seconds between looked-at frames")}, returns="number of indexed frames; then use search_visual", category="search", models=("siglip2-base:vision",))
def index_visual(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_io import Source
    from ._vision_text import embed_pictures

    src = Source(asset)
    every = max(float(p["every"]), asset.duration / 8000)
    ts, vs = [], []
    for f in src.frames(0, None, "bgr24", (224, 224), every):
        ts.append(f.t)
        vs.append(embed_pictures([f.img], lambda q, m: job.progress(0.01, m))[0])
        job.progress(f.t / max(0.1, asset.duration), f"indexing {f.t:.0f} s")
    path = job.file("index.npz")
    np.savez(path, t=np.array(ts, np.float32), v=np.stack(vs).astype(np.float16))
    return Result(data={"frames": len(ts), "every": every}, sidecar={"file": path, "frames": len(ts), "every": every, "model": "siglip2-base-patch16-224"}, use="search_visual(query=...) finds moments in this asset.")


@tool("search_visual", "video", "Find moments that look like a description ('a man on a bridge', 'close-up of hands'). Other languages rank correctly too, but only English scores tell whether it is there at all", {"query": P("", desc="What to look for"), "limit": P(8, 1, 50)}, returns="time ranges with scores from 0 to 1", category="search", models=("siglip2-base:text", "siglip2-base:tokenizer"))
def search_visual(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from pathlib import Path

    from ._vision_text import embed_texts

    if not str(p["query"]).strip():
        raise UserError("search_visual needs a query")
    idx = job.analysis.get("index_visual") or {}
    if not (idx.get("file") and Path(idx["file"]).exists()):
        idx = index_visual(job, asset, {"every": 0.5}).sidecar
    with np.load(idx["file"]) as z:
        t, v = z["t"], z["v"].astype(np.float32)
    q = str(p["query"]).strip()
    sims = v @ embed_texts([q, f"This is a photo of {q}."], lambda f, m: job.progress(0.5, m)).mean(0)
    step = float(idx["every"])
    smooth = np.convolve(np.pad(sims, 1, mode="edge"), [0.2, 0.6, 0.2], "valid")
    top = float(smooth.max())
    keep = smooth > max(0.05, top - 0.045)
    cuts = [c for c in (job.analysis.get("scene_detect") or {}).get("cuts", [])]
    hits: list[dict[str, Any]] = []
    i = 0
    while i < len(t):
        if not keep[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and keep[j + 1] and not any(t[j] < c <= t[j + 1] for c in cuts):
            j += 1
        k = i + int(sims[i : j + 1].argmax())
        lo = max([c for c in cuts if c <= t[i]] + [float(t[i]) - step / 2, 0.0])
        hi = min([c for c in cuts if c > t[j]] + [float(t[j]) + step / 2, asset.duration])
        hits.append({"start": round(lo, 2), "end": round(hi, 2), "best": round(min(float(t[k]), asset.duration - 0.5 / asset.fps), 2), "score": round(float(np.clip((smooth[i : j + 1].max() - 0.045) / 0.115, 0, 1)), 3)})
        i = j + 1
    hits.sort(key=lambda h: -h["score"])
    d: dict[str, Any] = {"matches": hits[: int(p["limit"])]}
    if not hits or hits[0]["score"] < 0.42:
        d["note"] = "Weak matches: these may not show it at all. Look at the frames; English queries give more reliable scores."
    return Result(data=d, use="Look at the frame at 'best' before cutting to it.")


# --------------------------------------------------------------------------- text in the picture


@tool(
    "ocr", "video,image", "Read text in the picture, with positions and the time it is on screen",
    {
        "every": P(0.5, 0.05, 30, "Video: seconds between looks; unchanged pictures are skipped"),
        "languages": P(None, desc="Language codes such as ['ro-RO','en-US']; empty = detect"),
        "min_height": P(0.0, 0, 1, "Ignore text smaller than this share of the frame height"),
        "words": P(False, desc="Also give the box of every word"),
        **RANGE,
    },
    returns="text items with box and start/end", category="search",
)  # fmt: skip
def ocr(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_apple import apple
    from ._vision_util import iou, r3, shrink

    langs = [p["languages"]] if isinstance(p["languages"], str) else list(p["languages"] or [])
    if langs:
        known = apple().call("langs")["langs"]
        full = [next((k for k in known if k == c or k.split("-")[0] == c.split("-")[0].lower()), None) for c in langs]
        if None in full:
            raise UserError(f"Cannot read language {langs[full.index(None)]!r}", f"Available: {', '.join(known)}")
        langs = [f for f in full if f]

    def read(img: np.ndarray) -> list[dict[str, Any]]:
        r = apple().call("vision", img=img, do=["text"], langs=langs, min_height=float(p["min_height"]), words=bool(p["words"]))["text"]
        return [q for q in r if q["conf"] >= 0.3 and q["text"].strip()]

    clean = lambda q: {k: v for k, v in q.items() if k != "quad" and (k != "words" or p["words"])}
    if asset.kind == "image":
        img, _ = bgra8(asset)
        got = r3(read(np.ascontiguousarray(shrink(img, 5000))))
        return Result(data={"items": [clean(q) for q in got[:120]], "text": "\n".join(q["text"] for q in got)[:4000]}, sidecar={"items": got})
    from ._vision_io import Source, span

    a0, b0 = span(asset, p)
    src = Source(asset)
    stop = b0 if b0 is not None else asset.duration
    items: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    prev: np.ndarray | None = None
    got: list[dict[str, Any]] = []
    every = float(p["every"])
    for f in src.frames(a0, b0, "bgra", src.fit(2560), every):
        th = shrink(f.img[..., :3], 320).astype(np.int16)
        if prev is None or np.abs(th - prev).max(-1).max() > 14:
            got = read(f.img)
            prev = th
        now = []
        for q in got:
            key = squash(q["text"])
            old = next((o for o in live if o not in now and like(squash(o["text"]), key) > 0.72 and (iou(o["box"], q["box"]) > 0.15 or abs(o["box"][1] - q["box"][1]) < 0.12 and abs(o["box"][0] - q["box"][0]) < 0.12)), None)
            if old is None:
                old = {**q, "start": f.t, "path": []}
                items.append(old)
            elif q["conf"] > old["conf"]:
                old |= {k: q[k] for k in ("text", "conf", "words")}
            old["end"] = min(f.t + every, stop)
            old["path"].append([f.t, *q["box"]])
            now.append(old)
        live = now + [o for o in live if o not in now and f.t - o["end"] < every * 1.1]
        job.progress((f.t - a0) / max(0.01, stop - a0), f"reading {f.t:.1f} s")
    for o in items:
        o["box"] = np.median([q[1:] for q in o["path"]], 0).tolist()
        if len(o["path"]) > 1 and np.ptp(np.array(o["path"])[:, 1:], 0).max() < 0.01:
            o["path"] = o["path"][:1]
    items = r3(sorted(items, key=lambda o: (o["start"], o["box"][1])))
    return Result(data={"items": [{k: o[k] for k in ("text", "start", "end", "box", "conf")} for o in items[:100]], "count": len(items)}, sidecar={"items": items, "every": every}, use="Boxes are [x0, y0, x1, y1] in 0..1: zoom to them, blur them, or read titles and signs.")


def squash(s: str) -> str:
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if c.isalnum())


def like(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    return 1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


@tool(
    "find_text", "video,image", "Find where and when a word, button or label is on screen (screen recordings, signs, titles)",
    {"query": P("", desc="Text to look for; small reading errors are forgiven"), "every": P(0.5, 0.05, 30, "Video: seconds between looks"), "languages": P(None, desc="Language codes; empty = detect"), **RANGE},
    returns="matches with box, centre and time range", category="search",
)  # fmt: skip
def find_text(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_util import r3

    want = squash(str(p["query"]))
    if not want:
        raise UserError("find_text needs a query")
    side = ocr(job, asset, {"every": p["every"], "languages": p["languages"], "min_height": 0.0, "words": True, "start": p["start"], "end": p["end"]}).sidecar
    out = []
    for o in side["items"]:
        best, box = 0.0, o["box"]
        words = [(squash(w), b) for w, b in o.get("words", [])]
        for i in range(len(words)):
            s = ""
            for j in range(i, min(len(words), i + 12)):
                s += words[j][0]
                r = like(s, want)
                if r > best:
                    bs = np.array([b for _, b in words[i : j + 1]])
                    best, box = r, [*bs[:, :2].min(0), *bs[:, 2:].max(0)]
        if best < 0.8 and want in squash(o["text"]):
            best = 0.9
        if best >= 0.75:
            out.append({"text": o["text"], "match": best, "box": box, "center": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], **({"start": o["start"], "end": o["end"]} if "start" in o else {})})
    out = r3(sorted(out, key=lambda q: (-round(q["match"], 1), q.get("start", 0))))
    if not out:
        seen = ", ".join(o["text"] for o in side["items"][:25])
        return Result(data={"matches": [], "note": f"Not found. Text on screen: {seen[:600] or 'none'}"}, sidecar={"matches": []})
    return Result(data={"matches": out[:40]}, sidecar={"matches": out}, use="Zoom to center, or put a highlight box around box during start..end.")


# --------------------------------------------------------------------------- screen recordings


@tool("detect_cursor", "video", "Screen recordings: follow the mouse pointer and find likely clicks, for automatic zooms", {**RANGE, "clean": P(True, desc="also write a copy of the recording without the pointer; screen_polish then draws a new one")}, returns="a motion track of the pointer, click times with positions, and the recording without its pointer", category="tracking")
def detect_cursor(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import cv2

    from ._vision_io import Source, span
    from ._vision_util import r3

    a0, b0 = span(asset, p)
    src = Source(asset)
    stop = b0 if b0 is not None else asset.duration
    W, H = src.fit(1920)
    seen: list[tuple[float, float, float]] = []
    past: deque[tuple[float, np.ndarray]] = deque(maxlen=30)
    spots_at: list[tuple[float, float, float, float, float]] = []  # t, x, y, w, h of the pointer
    change: list[tuple[float, float]] = []  # how much of the screen changed apart from the pointer
    prev: np.ndarray | None = None
    last: np.ndarray | None = None  # pointer box (x, y, w, h)
    tpl: tuple[np.ndarray, np.ndarray] | None = None
    big = max(10, round(W * 0.045))

    def blobs(m: np.ndarray) -> list[np.ndarray]:
        _, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, 5), np.uint8)))
        return [s for s in st[1:] if s[2] < big and s[3] < big and s[4] >= 30]

    def match(img: np.ndarray, x: float, y: float, reach: int) -> tuple[float, int, int]:
        assert tpl
        t, m = tpl
        x0, y0 = int(max(0, x - reach)), int(max(0, y - reach))
        win = img[y0 : int(y + reach + t.shape[0]), x0 : int(x + reach + t.shape[1])]
        if win.shape[0] < t.shape[0] or win.shape[1] < t.shape[1]:
            return 1.0, 0, 0
        r = cv2.matchTemplate(win, t, cv2.TM_SQDIFF, mask=m)
        v, _, at, _ = cv2.minMaxLoc(np.nan_to_num(r, nan=1e12, posinf=1e12))
        return float(np.sqrt(max(0.0, v) / max(1.0, float((m > 0).sum())))) / 255, x0 + at[0], y0 + at[1]

    for f in src.frames(a0, b0, "gray", (W, H), 1 / 30 if src.fps > 31 else 0.0):
        img = f.img
        job.progress((0.4 if p["clean"] else 1.0) * (f.t - a0) / max(0.01, stop - a0), f"pointer at {f.t:.1f} s")
        if prev is None:
            prev = img
            past.append((f.t, img))
            continue
        moved = (cv2.absdiff(img, prev) > 16).astype(np.uint8)
        share = float(moved.mean())
        spots = blobs(moved) if 0 < share < 0.02 else []
        here: np.ndarray | None = None
        if tpl is not None and last is not None:
            e, x, y = match(img, last[0], last[1], round(W * 0.03) if share == 0 else round(W * 0.16))
            if e < 0.07:
                here = np.array([x, y, last[2], last[3]])
        if here is None and spots and len(spots) != 2 and len(past) > 1:
            # Slow: the old and new place touch, and what overlaps looks unchanged. Compare with a frame far enough back that they are
            # apart, take the whole pointer from there, then trace it back through the frames in between.
            for lag in (1, 2, 3, 5, 8, 13, 21, 30):
                if lag > len(past):
                    break
                two = sorted(blobs((cv2.absdiff(img, past[-lag][1]) > 16).astype(np.uint8)), key=lambda q: -q[4])
                if len(two) < 2 or (len(two) > 2 and two[2][4] > 0.25 * two[1][4]):  # specks from compression may stay
                    continue
                two = two[:2]
                on = [float(moved[q[1] : q[1] + q[3], q[0] : q[0] + q[2]].sum()) for q in two]
                x, y, w, h = (int(v) for v in two[int(np.argmax(on))][:4])
                if min(on) > 0.3 * max(on) or min(w, h) < 6:
                    continue
                m = (cv2.absdiff(img, past[-lag][1])[y : y + h, x : x + w] > 16).astype(np.uint8)
                tpl = (img[y : y + h, x : x + w].copy(), m * 255)
                here = np.array([x, y, w, h])
                bx, by, back = float(x), float(y), []
                for bt, bimg in reversed(past):
                    e, nx, ny = match(bimg, bx, by, round(W * 0.04))
                    if e >= 0.07 or (seen and bt <= seen[-1][0]):
                        break
                    bx, by = nx, ny
                    back.append((bt, (nx + 2) / W, (ny + 2) / H))
                seen += reversed(back)
                spots_at += [(q[0], q[1] - 2 / W, q[2] - 2 / H, w / W, h / H) for q in reversed(back)]
                break
        if here is None and len(spots) == 2:
            # the pointer left one place and arrived at another; it arrived where the new picture has the odd one out
            if last is not None:
                far = [np.hypot(s[0] - last[0], s[1] - last[1]) for s in spots]
                b = spots[int(np.argmax(far))]
            else:
                edge = lambda im, s: float(cv2.Laplacian(im[s[1] : s[1] + s[3], s[0] : s[0] + s[2]], cv2.CV_32F).std())  # noqa: E731
                gain = [edge(img, s) - edge(prev, s) for s in spots]
                b = spots[int(np.argmax(gain))] if max(gain) > 0 else None
            if b is not None:
                x, y, w, h = (int(v) for v in b[:4])
                m = moved[y : y + h, x : x + w]
                if m.sum() > 20:
                    tpl = (img[y : y + h, x : x + w].copy(), m * 255)
                    here = np.array([x, y, w, h])
        own = 0.0
        if here is not None:
            for q in (here, last):
                if q is not None:
                    own += float(moved[max(0, int(q[1]) - 3) : int(q[1] + q[3]) + 3, max(0, int(q[0]) - 3) : int(q[0] + q[2]) + 3].sum())
            last = here
            seen.append((f.t, (here[0] + 2) / W, (here[1] + 2) / H))
            spots_at.append((f.t, here[0] / W, here[1] / H, here[2] / W, here[3] / H))
        change.append((f.t, max(0.0, share - own / (W * H))))
        prev = img
        past.append((f.t, img))
    if len(seen) < 5 or len(seen) < 0.08 * len(change):
        raise UserError(f"No mouse pointer found in {asset.name}", "This works on screen recordings where the pointer is visible. Use find_text or track instead.")
    v = np.array(seen)
    ts = np.array([c[0] for c in change])
    x, y = np.interp(ts, v[:, 0], v[:, 1]), np.interp(ts, v[:, 0], v[:, 2])
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1 / 30
    speed = np.hypot(np.gradient(x), np.gradient(y) * H / W) / dt
    clicks: list[dict[str, Any]] = []
    for i, (t, c) in enumerate(change):
        if c < 0.0012 or (clicks and t - clicks[-1]["t"] < 0.5):
            continue
        k = (ts > t - 0.45) & (ts <= t + 1e-6)
        rest = k & (speed < 0.05)
        if rest.sum() * dt > 0.1:
            j = int(np.flatnonzero(rest)[-1])
            clicks.append({"t": round(float(ts[j]), 3), "x": round(float(x[j]), 4), "y": round(float(y[j]), 4), "changed": round(c, 4)})
    tr = {"name": f"{asset.name} pointer", "kind": "point", "ref_t": round(float(ts[0]), 4), "t": r3(ts), "x": r3(x), "y": r3(y), "scale": [1.0] * len(ts), "rotation": [0.0] * len(ts)}
    made: list[NewAsset] = []
    if p["clean"]:
        from ._vision_cursor import cleaned, patches
        from ._vision_frames import write_picture

        n = max(0.01, stop - a0)
        got = patches(src, spots_at, a0, b0, lambda t: job.progress(0.4 + 0.3 * (t - a0) / n, f"what the pointer hides, {t:.1f} s"))
        path = job.file("clean.mov")
        write_picture(path, src, cleaned(src, got, a0, b0, lambda t: job.progress(0.7 + 0.3 * (t - a0) / n, f"without the pointer, {t:.1f} s")), a0, b0, quality=92)
        made = [NewAsset(path, f"{asset.name} without pointer", same=True)]
    return Result(data={"clicks": clicks[:60], "count": len(clicks), "seen_share": round(len(seen) / len(change), 3)}, sidecar={"clicks": clicks}, assets=made, tracks=[tr], use="op screen_polish does all of this. By hand: Zoom to the click positions shortly before their times. Clicks are inferred from screen changes under a resting pointer, so check them.")
