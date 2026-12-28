"""Layered Photoshop files: one pixel layer per clip out, one image asset per layer in."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import anim
from ..core.anim import EvalCtx
from ..core.color import parse_color
from ..core.errors import UserError
from ..core.links import reader
from ..core.model import Clip, Project, Sequence, Track, Transform
from ..core.store import slugify

if TYPE_CHECKING:
    from ..server.engine import Engine

# our name -> Photoshop's; what is missing has no counterpart there
MODES = {
    "normal": "NORMAL", "dissolve": "DISSOLVE", "multiply": "MULTIPLY", "screen": "SCREEN", "overlay": "OVERLAY", "darken": "DARKEN", "lighten": "LIGHTEN", "color_dodge": "COLOR_DODGE", "color_burn": "COLOR_BURN",
    "hard_light": "HARD_LIGHT", "soft_light": "SOFT_LIGHT", "difference": "DIFFERENCE", "exclusion": "EXCLUSION", "add": "LINEAR_DODGE", "linear_dodge": "LINEAR_DODGE", "subtract": "SUBTRACT", "divide": "DIVIDE",
    "linear_burn": "LINEAR_BURN", "linear_light": "LINEAR_LIGHT", "vivid_light": "VIVID_LIGHT", "pin_light": "PIN_LIGHT", "hard_mix": "HARD_MIX", "hue": "HUE", "saturation": "SATURATION", "color": "COLOR",
    "luminosity": "LUMINOSITY", "darker_color": "DARKER_COLOR", "lighter_color": "LIGHTER_COLOR",
}  # fmt: skip


def _tools() -> tuple[Any, Any]:
    try:
        from psd_tools import PSDImage
        from psd_tools.constants import BlendMode
    except ImportError:
        raise UserError("PSD files need psd-tools", "Run: ./setup.sh extras") from None
    return PSDImage, BlendMode


def _options(o: dict[str, Any], known: dict[str, Any]) -> dict[str, Any]:
    bad = [k for k in o if k not in known]
    if bad:
        raise UserError(f"Unknown PSD option {', '.join(map(repr, bad))}", f"Options: {', '.join(known)}")
    return known | o


def _title(doc: Project, c: Clip) -> str:
    s = c.name or (c.text.text if c.text else "") or (doc.assets[c.asset].name if c.asset in doc.assets else "") or c.kind  # type: ignore[index]
    return re.sub(r"\s+", " ", s).strip()[:60] or c.kind


def export_psd(eng: Engine, project: str, path: str, sequence: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the layers of a sequence at one moment as a .psd."""
    from PIL import Image

    from ..photo.base import gpu
    from ..render.compositor import blend_id
    from ..render.html import prepare

    PSDImage, BlendMode = _tools()
    o = _options(options or {}, {"time": 0.0, "scale": 1.0})
    doc = eng.store(project).doc.model_copy(deep=True)
    seq = doc.seq(sequence)
    if seq.end() <= 0:
        raise UserError("The sequence is empty: nothing to export")
    dest = Path(path).expanduser()
    if dest.is_dir() or not dest.suffix:
        dest = dest / f"{doc.id}.psd"
    if dest.suffix.lower() != ".psd":
        raise UserError(f"Not a .psd path: {dest}")
    t, k = min(float(o["time"]), max(0.0, seq.end() - 1 / seq.fps)), float(o["scale"])
    W, H = max(2, round(seq.width * k)), max(2, round(seq.height * k))
    if max(W, H) > 16384:
        raise UserError(f"{W}x{H} is too large to render (16384 px a side)", "Use a smaller scale")
    prepare(doc, seq)
    mattes = {c.matte.clip for tr in seq.tracks for c in tr.clips if c.matte and c.matte.clip}
    solo = any(tr.solo for tr in seq.tracks if tr.type == "video")
    psd = PSDImage.new("RGB", (W, H), color=(255, 255, 255))
    notes: list[str] = []
    rows: list[dict[str, Any]] = []

    def shot(d: Project, only: set[str] | None, transparent: bool) -> np.ndarray:
        def go(r: Any) -> np.ndarray:
            r.set_doc(d)
            r.audio = None
            return r.rgba(t, k, seq.id, only, transparent)

        a = gpu(eng, go)
        return a if a.shape[:2] == (H, W) else np.asarray(Image.fromarray(a).resize((W, H)))

    def add(a: np.ndarray, name: str, opacity: float = 1.0, mode: str = "normal", visible: bool = True) -> None:
        al = a[..., 3]
        xs, ys = np.nonzero(al.max(0))[0], np.nonzero(al.max(1))[0]
        if not len(xs):
            notes.append(f"{name}: nothing visible at {t:.2f}s, left out")
            return
        x0, y0, x1, y1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
        ps = MODES.get(mode)
        if ps is None:
            notes.append(f"{name}: blend mode {mode} does not exist in Photoshop, saved as normal")
            ps = "NORMAL"
        im = Image.fromarray(np.ascontiguousarray(a[y0:y1, x0:x1]), "RGBA")
        la = psd.create_pixel_layer(im, name=name, top=y0, left=x0, opacity=round(max(0.0, min(1.0, opacity)) * 255), blend_mode=getattr(BlendMode, ps))
        la.visible = visible
        rows.append({"name": name, "box": [x0, y0, x1, y1], "opacity": round(opacity, 3), "blend": ps.lower()})

    if parse_color(seq.background)[3] > 0:
        c4 = parse_color(seq.background)
        add(np.full((H, W, 4), [round(v * 255) for v in c4], np.uint8), "Background")
    below: set[str] = set()
    for tr in seq.tracks:
        if tr.type != "video" or tr.hidden or (solo and not tr.solo):
            continue
        for c in sorted(tr.clips, key=lambda q: q.start):
            if not c.enabled or c.id in mattes or c.kind == "null":
                continue
            if not (c.start - 1e-6 <= t < c.end + 1e-6):
                continue
            below.add(c.id)
            name = _title(doc, c)
            ctx = EvalCtx(t=t - c.start, dur=c.duration, T=t, fps=seq.fps, w=seq.width, h=seq.height, clip=reader(seq))
            if c.kind == "adjustment":
                add(shot(doc, set(below), parse_color(seq.background)[3] < 1), f"{name} (merged)")
                notes.append(f"{name}: an adjustment layer has no pixels of its own, so the picture up to it was merged into one layer")
                continue
            blend_id(c.blend)
            one = doc.model_copy(deep=True)
            hit = one.seq(seq.id).find(c.id)
            assert hit
            otr, oc = hit
            oc.opacity, oc.blend, otr.opacity, otr.blend = 1.0, "normal", 1.0, "normal"
            one.seq(seq.id).effects = []
            op = anim.num(c.opacity, ctx) * anim.num(tr.opacity, ctx)
            add(shot(one, {c.id}, True), name, op, c.blend if c.blend != "normal" else tr.blend)
    if seq.effects:
        add(shot(doc, None, parse_color(seq.background)[3] < 1), "Finished look (merged)")
        notes.append("Effects over the whole picture were merged into the top layer; hide it to work on the layers below")
    if not rows:
        raise UserError(f"No layer is visible at {t:.2f}s")
    dest.parent.mkdir(parents=True, exist_ok=True)
    psd.save(str(dest))
    return {"path": str(dest), "size": f"{W}x{H}", "mb": round(dest.stat().st_size / 1e6, 2), "layers": rows, **({"notes": notes} if notes else {}), "limits": "Text, shapes and effects are saved as pixels; positions, names, opacity and blend modes stay editable."}


def import_psd(eng: Engine, project: str, path: str, sequence: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every layer of a .psd becomes an image asset, placed in a new sequence as it was."""
    from ..media.probe import probe

    PSDImage, _ = _tools()
    o = _options(options or {}, {"place": True, "hidden": False, "duration": 5.0})
    f = Path(path).expanduser()
    if not f.is_file():
        raise UserError(f"File not found: {f}")
    try:
        psd = PSDImage.open(f)
    except Exception as e:
        raise UserError(f"Cannot read {f.name}: {e}") from None
    st = eng.store(project)
    folder = st.folder / "media" / f"psd-{slugify(f.stem)}"
    folder.mkdir(parents=True, exist_ok=True)
    back = {v.lower(): k for k, v in reversed(MODES.items())}
    notes: list[str] = []
    got: list[dict[str, Any]] = []

    def walk(group: Any, opacity: float, shown: bool, trail: str) -> None:
        for la in group:
            vis = shown and la.visible
            if la.is_group():
                if la.blend_mode.name.lower() not in ("pass_through", "normal"):
                    notes.append(f"group {la.name}: its blend mode {la.blend_mode.name.lower()} was dropped")
                walk(la, opacity * la.opacity / 255, vis, f"{trail}{la.name}/")
                continue
            if not vis and not o["hidden"]:
                notes.append(f"{trail}{la.name}: hidden, left out (options.hidden=true brings it in, disabled)")
                continue
            try:
                strength = la.opacity / 255
                la.visible, la.opacity = True, 255  # opacity is set on the clip, so it must not be in the pixels too
                im = la.composite() if la.width and la.height else None
            except Exception as e:
                notes.append(f"{trail}{la.name}: could not be read ({type(e).__name__})")
                continue
            if im is None or im.width < 1:
                notes.append(f"{trail}{la.name}: a {la.kind} layer without pixels, left out")
                continue
            dest = folder / f"{len(got):02d}-{slugify(la.name) or 'layer'}.png"
            im.convert("RGBA").save(dest)
            mode = back.get(la.blend_mode.name.lower(), "normal")
            got.append({"file": dest, "name": la.name, "left": la.left, "top": la.top, "w": im.width, "h": im.height, "opacity": opacity * strength, "blend": mode, "visible": vis, "text": getattr(la, "text", None) if la.kind == "type" else None})

    walk(psd, 1.0, True, "")
    if not got:  # a flat file still has its picture
        im = psd.composite()
        dest = folder / "00-picture.png"
        im.convert("RGBA").save(dest)
        got.append({"file": dest, "name": f.stem, "left": 0, "top": 0, "w": im.width, "h": im.height, "opacity": 1.0, "blend": "normal", "visible": True, "text": None})
        notes.append("the file has no separate layers")
    W, H = psd.width, psd.height
    with st.edit(f"import {f.name}") as doc:
        tracks = []
        rows = []
        for g in got:
            a = probe(g["file"])
            a.name, a.tags = g["name"], ["psd"]
            same = next((q for q in doc.assets.values() if q.path == a.path), None)
            if same:
                a.id, a.covers, a.private = same.id, same.covers, same.private
            doc.assets[a.id] = a
            rows.append({"asset": a.id, "name": g["name"], "position": [g["left"], g["top"]], "size": f"{g['w']}x{g['h']}", **({"text": g["text"]} if g["text"] else {})})
            c = Clip(
                kind="image", asset=a.id, name=g["name"], duration=float(o["duration"]), fit="none", opacity=round(g["opacity"], 4), blend=g["blend"], enabled=g["visible"], note=f"Text: {g['text']}" if g["text"] else None,
                transform=Transform(x=g["left"] + g["w"] / 2, y=g["top"] + g["h"] / 2),
            )  # fmt: skip
            tracks.append(Track(name=g["name"][:24], clips=[c]))
        sid = None
        if o["place"]:
            s = Sequence(name=sequence or f.stem, width=max(2, math.ceil(W / 2) * 2), height=max(2, math.ceil(H / 2) * 2), background="#00000000", tracks=tracks)
            doc.sequences[s.id] = s
            sid = s.id
    return {"layers": rows, "canvas": f"{W}x{H}", **({"sequence": sid} if sid else {}), **({"notes": notes} if notes else {})}
