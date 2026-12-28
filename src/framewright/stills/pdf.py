"""PDF files with several pages, for documents and carousels. All text can be selected and found by a search; plain text is also sharp at any size."""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skia

from ..core import anim
from ..core.anim import EvalCtx
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence
from ..render.text import Layout, current_text, layout_text
from ..render.skutil import paint


@dataclass
class Line:
    """The text of one clip and where it stands."""

    lay: Layout
    matrix: skia.Matrix
    real: bool  # drawn as outlines; otherwise the letters are part of the picture
    clip: str = ""


@dataclass
class Page:
    w: int
    h: int
    picture: np.ndarray  # RGB, without the text that is drawn as outlines
    text: list[Line] = field(default_factory=list)


def _box(lay: Layout, m: skia.Matrix) -> tuple[float, float, float, float]:
    r = m.mapRect(skia.Rect.MakeWH(lay.w, lay.h))
    return r.left(), r.top(), r.right(), r.bottom()


def _plain(c: Clip, lay: Layout, t: float) -> bool:
    """Is this nothing but letters in one place? Then the letters can be drawn as outlines."""
    s, tf = c.text, c.transform
    if s is None:
        return False
    moving = any(a is not None and x0 <= t - c.start < x1 for a, x0, x1 in ((c.anim_in, 0.0, (c.anim_in.delay + c.anim_in.duration) if c.anim_in else 0), (c.anim_out, c.duration - (c.anim_out.duration if c.anim_out else 0), c.duration + 1))) or c.anim_loop is not None
    fancy = s.gradient or s.strokes or s.shadows or s.glow or s.box or s.curve or s.path or s.vertical or s.extrude or s.texture or s.live is not None or s.typewriter or s.counter or s.underline or s.strike or any(q.gradient or q.strokes or q.highlight or q.underline or q.strike for q in s.spans)
    placed = tf.rotate_x == 0 and tf.rotate_y == 0 and tf.z == 0 and tf.skew_x == 0 and tf.skew_y == 0 and not tf.flip_h and not tf.flip_v and tf.corners is None
    letters = not any(k.font.color for k in lay.clusters)  # emoji are pictures
    return not (moving or fancy or c.effects or c.masks or c.matte or c.motion_blur or c.parent or c.follow or c.border or c.blend != "normal" or c.opacity != 1 or any(isinstance(v, dict) for v in (c.crop.left, c.crop.top, c.crop.right, c.crop.bottom))) and placed and letters


def lines(doc: Project, seq: Sequence, t: float) -> list[Line]:
    """Every text clip on screen at t."""
    from ..core.links import reader
    from .layout import box_of

    out: list[Line] = []
    whole = bool(seq.effects or seq.camera)
    above: list[tuple[float, float, float, float]] = []  # what lies on top of the tracks still to come
    for tr in reversed([q for q in seq.tracks if q.type == "video" and not q.hidden]):
        here = [c for c in tr.clips if c.enabled and c.start <= t < c.end + 1e-6]
        for c in here:
            if c.kind != "text" or c.text is None:
                if c.kind != "null":
                    above.append(box_of(doc, seq, c, t) or (0, 0, seq.width, seq.height))
                continue
            ctx = EvalCtx(t=t - c.start, dur=c.duration, T=t, fps=seq.fps, w=seq.width, h=seq.height, clip=reader(seq))
            lay = layout_text(c.text, ctx, current_text(c.text, ctx))
            if not lay.clusters:
                continue
            tf = c.transform
            ax, ay = anim.vec2(tf.anchor, ctx)
            sx, sy = anim.vec2(tf.scale, ctx)
            m = skia.Matrix()
            m.setTranslate(anim.num(tf.x, ctx, seq.width), anim.num(tf.y, ctx, seq.height))
            m.preRotate(anim.num(tf.rotation, ctx))
            m.preScale(sx, sy)
            m.preTranslate(-ax * lay.w, -ay * lay.h)
            b = _box(lay, m)
            covered = any(b[0] < q[2] and b[2] > q[0] and b[1] < q[3] and b[3] > q[1] for q in above)
            out.append(Line(lay, m, _plain(c, lay, t) and not covered and not whole and not tr.effects and tr.opacity == 1 and tr.blend == "normal", c.id))
            if not out[-1].real:
                above.append(b)
    out.reverse()
    return out


def page(frames: Callable[..., list[np.ndarray]], doc: Project, seq: Sequence, t: float = 0.0) -> Page:
    """One page from a sequence. Letters become outlines only where that gives the same picture."""
    full = frames(doc, seq.id, [t], None)[0]
    found = lines(doc, seq, t)
    real = [q for q in found if q.real]
    if real:
        ids = {c.id for tr in seq.tracks for c in tr.clips} - {q.clip for q in real}
        bare = frames(doc, seq.id, [t], None, ids)[0] if ids else np.full_like(full, 0)
        if not ids:
            from ..core.color import parse_color

            bare[...] = [round(v * 255) for v in parse_color(seq.background)]
        ok = _same(full, bare, real)
        for q, good in zip(real, ok):
            q.real = good
        if not all(ok):  # one of them looks different: it stays in the picture
            keep = ids | {q.clip for q in real if not q.real}
            bare = frames(doc, seq.id, [t], None, keep)[0]
        full = bare
    return Page(seq.width, seq.height, np.ascontiguousarray(full[..., :3]), found)


def _same(full: np.ndarray, bare: np.ndarray, real: list[Line]) -> list[bool]:
    """Draw the letters onto the picture without them and compare with how the page really looks."""
    a = np.ascontiguousarray(bare).copy()
    a[..., 3] = 255
    s = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(a.shape[1], a.shape[0], skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), a, a.shape[1] * 4)
    for q in real:
        write(s.getCanvas(), q)
    s.flushAndSubmit()
    d = np.abs(a[..., :3].astype(np.int16) - full[..., :3].astype(np.int16)).max(2).astype(np.uint8)
    d = cv2.erode(d, np.ones((3, 3), np.uint8))  # a pixel of difference along an edge is only smoothing
    out = []
    for q in real:
        x0, y0, x1, y1 = (round(v) for v in _box(q.lay, q.matrix))
        part = d[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
        out.append(bool(part.size) and float((part > 48).mean()) < 0.0006)
    return out


def write(cv: skia.Canvas, q: Line) -> None:
    """The letters as outlines: exactly as on the timeline, and sharp at any size."""
    cv.save()
    cv.concat(q.matrix)
    for c in q.lay.clusters:
        cv.drawPath(c.path(), paint(q.lay.styles[c.style].color))
    cv.restore()


@lru_cache(1)
def _reader_faces() -> list[Any]:
    """Fonts with honest widths for the words that are read by machines and never seen; between them they know every script."""
    from ..core.paths import REPO

    root = Path("/System/Library/Fonts/Supplemental")
    found = [skia.Typeface.MakeFromFile(str(p)) for p in (root / "Arial.ttf", root / "Arial Unicode.ttf", *sorted((REPO / "assets" / "fonts").glob("NotoSans*.ttf"))) if p.exists()]
    return [q for q in found if q is not None] or [skia.Typeface.MakeDefault()]


def _reader_face(text: str) -> Any:
    faces = _reader_faces()
    return next((q for q in faces if all(q.unicharToGlyph(ord(ch)) for ch in text if not ch.isspace())), faces[0])


def hide(cv: skia.Canvas, q: Line) -> None:
    """The words as text, to be covered by the page: found by a search, selected and copied, read aloud. Every word is stretched to its real width."""
    cv.save()
    cv.concat(q.matrix)
    words: dict[tuple[int, int], list[Any]] = {}
    for c in q.lay.clusters:
        words.setdefault((c.line, c.word), []).append(c)
    for cs in words.values():
        text = "".join(c.text for c in sorted(cs, key=lambda c: c.ci)).strip()
        x0, x1 = min(c.x for c in cs), max(c.x + c.adv for c in cs)
        font = skia.Font(_reader_face(text), cs[0].size)
        font.setSubpixel(True)
        font.setLinearMetrics(True)
        font.setHinting(skia.FontHinting.kNone)
        wide = font.measureText(text)
        if not text or wide <= 0 or x1 <= x0:
            continue
        font.setScaleX((x1 - x0) / wide)
        b = skia.TextBlobBuilder()
        b.allocRun(text + " ", font, x0, cs[0].y)
        if (blob := b.make()) is not None:
            cv.drawTextBlob(blob, 0, 0, paint((0.5, 0.5, 0.5, 1.0)))
    cv.restore()


def _packed(a: np.ndarray, quality: int) -> bytes:
    """The smaller of the two: flat colours do better without loss, photos as JPEG."""
    from PIL import Image

    im = Image.fromarray(a)
    j = io.BytesIO()
    im.save(j, "JPEG", quality=quality, subsampling=0 if quality >= 88 else 2, optimize=True)
    if quality < 80:
        return j.getvalue()
    p = io.BytesIO()
    im.save(p, "PNG", compress_level=9)
    return min((p.getvalue(), j.getvalue()), key=len)


def save(pages: list[Page], path: Path, *, title: str = "", dpi: float = 72, max_mb: float | None = None, quality: int = 92) -> dict[str, Any]:
    """Write the file; when it is over max_mb the pictures get more compression, then fewer pixels. The text never suffers."""
    if not pages:
        raise UserError("A PDF needs at least one page")
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [(quality, 1.0)] + [q for q in ((84, 1.0), (74, 1.0), (66, 0.8), (60, 0.62), (52, 0.5)) if q[0] < quality]
    used = steps[0]
    tmp = path.with_name(f".{path.stem}.part.pdf")  # an older file stays whole until the new one is
    try:
        for used in steps:
            _write(pages, tmp, title, dpi, *used)
            if not max_mb or tmp.stat().st_size <= max_mb * 1e6:
                break
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    size = path.stat().st_size / 1e6
    out: dict[str, Any] = {"path": str(path), "pages": len(pages), "mb": round(size, 2), "page_size": f"{pages[0].w}x{pages[0].h} px, {pages[0].w / dpi * 2.54:.1f} x {pages[0].h / dpi * 2.54:.1f} cm"}
    real, all_ = sum(q.real for p in pages for q in p.text), sum(len(p.text) for p in pages)
    out["text"] = f"all {all_} texts can be selected and searched; {real} of them are drawn as outlines and stay sharp at any size, the others (shadows, effects, things in front) are part of the picture" if all_ else "no text of its own: the pages are pictures"
    if used != steps[0]:
        out["compressed"] = f"pictures at quality {used[0]}" + (f" and {used[1]:.0%} of their pixels" if used[1] < 1 else "")
    if max_mb and size > max_mb:
        out["too_large"] = f"still {size:.1f} MB, over the {max_mb:g} MB asked for: use fewer pages or simpler pictures"
    return out


def _write(pages: list[Page], path: Path, title: str, dpi: float, quality: int, scale: float) -> None:
    stream = skia.FILEWStream(str(path))
    meta = skia.PDF.Metadata()
    meta.fTitle, meta.fCreator, meta.fProducer = title, "Framewright", "Framewright"
    meta.fEncodingQuality = 101  # pictures go in as they were packed
    doc = skia.PDF.MakeDocument(stream, meta)
    k = 72 / dpi
    try:
        for p in pages:
            cv = doc.beginPage(p.w * k, p.h * k)
            cv.scale(k, k)
            for q in p.text:
                hide(cv, q)  # below the picture
            a = p.picture if scale == 1 else cv2.resize(p.picture, (max(1, round(p.w * scale)), max(1, round(p.h * scale))), interpolation=cv2.INTER_AREA)
            im = skia.Image.MakeFromEncoded(skia.Data.MakeWithCopy(_packed(a, quality)))  # pages are written at the end, so the file must own its pictures
            cv.drawImageRect(im, skia.Rect.MakeWH(p.w, p.h), skia.SamplingOptions(skia.FilterMode.kLinear))
            for q in p.text:
                if q.real:
                    write(cv, q)
            doc.endPage()
    except BaseException:
        doc.abort()  # a half-written document must not outlive its stream
        raise
    doc.close()
    stream.flush()
    del doc, stream
