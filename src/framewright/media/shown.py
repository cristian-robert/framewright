"""The one way to the pictures of a media file. Whatever is read here has its private places covered, with the covers of every file it is related to.

    a = shown(doc, doc.asset("a_1"))        # may be read; raises when a relative was covered and this file shows those things somewhere else
    a = bare(asset, "finds faces, returns boxes only")   # without covers, for a reason that a person can check

    picture(a)    a still as float RGBA         film(a).frame(t)    a frame of a video as RGBA bytes, upright
    file(a)       a path for programs that open files themselves: the original, or a copy with the covers drawn in
    ai._vision_io.Source(a)    frames in order, for the media tools

Everything that opens the file of an asset in another way is listed with its reason in tests/test_ways_in.py, which fails for a new one.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Cover, Project

PICTURES = ("video", "image", "svg", "matte", "psd")
# media tools that leave everything in its place; only for files made before Asset.same_view was kept
STAYS = {"interpolate_frames", "motion_blur", "denoise_video", "upscale", "deflicker", "deinterlace", "inpaint", "remove_text", "remove_background", "segment_object", "face_parts", "depth", "detect_cursor"}


class Shown(Asset):
    """A media file that may be read: covers holds all that hold for it. bare: why it is read without them."""

    bare: str = ""


def bare(a: Asset, why: str) -> Shown:
    """The file as it is. For work that finds the private places, or gives out numbers and never a picture or its words."""
    assert why
    return Shown.model_construct(**{**dict(a), "covers": [], "bare": why})


def shown(doc: Project | None, a: Asset) -> Shown:
    """The file with every cover that holds for it."""
    if isinstance(a, Shown):
        return a
    if doc is None or not any(q.covers for q in doc.assets.values()):
        return Shown.model_construct(**{**dict(a), "bare": ""})
    if d := doubt(doc, a):
        raise UserError(refusal(a, d[0]), way_out(a, *d))
    cs = covers_for(doc, a)
    if a.kind == "matte" or {"matte", "depth"} & set(a.tags[:1]):  # black and white that steers another picture: a colour or a second blur would cut into that one
        cs = [c.model_copy(update={"style": "blur", "color": None}) for c in cs if mark(c) not in a.drawn]
    return Shown.model_construct(**{**dict(a), "covers": cs, "bare": ""})


@lru_cache(4096)
def _real(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


def on_disk(doc: Project | None, path: str | Path) -> Shown:
    """A file somebody named by its path. When the project knows it, it comes with its covers."""
    from .probe import probe

    a = next((q for q in doc.assets.values() if _real(q.path) == _real(str(path))), None) if doc else None
    return shown(doc, a or probe(str(path)))


def alone(doc: Project, a: Asset) -> Asset:
    """The file as it goes into another project, where its relatives are missing: it takes all covers along."""
    q = shown(doc, a)
    looked = next((p.private for p in alike(doc, a) if p.private), {})
    return Asset.model_construct(**{**{k: getattr(q, k) for k in Asset.model_fields}, "covers": [c.model_copy(deep=True) for c in q.covers], "private": looked, "derived_from": None, "take_of": None, "same_view": None, "moment": None, "drawn": []})


def refusal(a: Asset, by: Asset) -> str:
    return f"{a.name or a.id} is not shown: private places of {by.name or by.id} are covered, and this file shows the same things somewhere else"


def way_out(a: Asset, by: Asset, hand: bool) -> str:
    again = f", or make it again from {by.id}" if a.derived_from == by.id and a.tags[1:] else ""
    if hand:
        return f'Places of {by.id} were covered by hand, and a search does not find those: cover them here too with {{"op":"cover","asset":"{a.id}","add":[{{"box":[...]}}]}}{again}'
    return f"media_tool hide_private on {a.id} finds and covers them" + (", and so does op new_take" if a.take_of == by.id else again)


def need(a: Asset) -> Shown:
    """Stops code that takes an asset out of a project and opens it as it is."""
    if not isinstance(a, Shown):
        raise TypeError(f"{a.id} was not opened through media.shown: use shown(doc, asset), or bare(asset, why)")
    return a


# --------------------------------------------------------------------------- which covers hold for a file


def _stays(p: Asset, q: Asset) -> bool:
    """p was made from q and shows everything at the same place and time."""
    if p.derived_from != q.id or p.moment is not None:
        return False
    if p.same_view is None:
        return bool(STAYS & set(p.tags)) and abs(p.duration - q.duration) < 0.12 and p.height > 0 and q.height > 0 and abs(p.width / p.height - q.width / q.height) < 0.01
    return p.same_view


def alike(doc: Project, a: Asset) -> list[Asset]:
    """The file and all that show the same at the same place and time: what it was made from, copies of it, the same file again."""
    out, ids = [a], {a.id}
    for q in out:
        for p in doc.assets.values():
            if p.id not in ids and p.kind in PICTURES and (_real(p.path) == _real(q.path) or _stays(p, q) or _stays(q, p)):
                out.append(p)
                ids.add(p.id)
    return out


def covers_for(doc: Project, a: Asset) -> list[Cover]:
    """Its own covers and those of its relatives."""
    from ..render.covers import places

    if isinstance(a, Shown):
        return a.covers
    if not any(q.covers for q in doc.assets.values()):
        return a.covers
    out: dict[str, Cover] = {}
    for q in alike(doc, a):
        out |= {c.id: c for c in q.covers}
        film = doc.assets.get(q.derived_from or "") if q.moment is not None else None
        for c in covers_for(doc, film) if film else []:
            if at := places(c, q.moment or 0.0):
                out[c.id] = c.model_copy(update={"paths": [[[0.0, *b]] for b in at]})
    return list(out.values())


def mark(c: Cover) -> str:
    """The same for covers of the same places, whatever they look like."""
    return hashlib.sha1(json.dumps(c.paths).encode()).hexdigest()[:12]


def doubt(doc: Project, a: Asset, seen: frozenset[str] = frozenset()) -> tuple[Asset, bool] | None:
    """(the relative, whether its places were covered by hand) when a relative has covers and this file shows those things at places nobody knows:
    it was stabilised, or is another take. A search of its own settles that, and so does making it again from the covered file."""
    if isinstance(a, Shown) or a.kind not in PICTURES:
        return None
    group = alike(doc, a)
    seen = seen | {q.id for q in group}
    looked = next((q.private for q in group if q.private), {})
    whole = bool(looked) and (a.kind != "video" or _all_of_it(looked, a.duration))
    hands = len({c.id for q in group for c in q.covers if c.what == "place"})
    for q in group:
        near: list[tuple[Asset, list[Cover]]] = []
        for i in (q.derived_from, q.take_of):
            if (p := doc.assets.get(i or "")) and p.id not in seen and p.kind in PICTURES and q.moment is None:
                near.append((p, [c for c in covers_for(doc, p) if i == q.take_of or mark(c) not in q.drawn]))
        near += [(p, p.covers) for p in doc.assets.values() if q.id in (p.derived_from, p.take_of) and p.id not in seen and p.kind in PICTURES]
        for p, cs in near:
            wanted = next((r.private for r in alike(doc, p) if r.private), {})
            if any(c.what != "place" for c in cs) and not (whole and _covers_the_search(looked, wanted, {c.what for c in cs})):
                return p, False
            if len({c.id for c in cs if c.what == "place"}) > hands:
                return p, True
            if not whole and doubt(doc, p, seen):
                return p, False
    return None


def ranges(private: dict[str, Any]) -> list[list[float]]:
    """The parts of a file that were searched."""
    return [[float(u), float(v)] for u, v in private.get("ranges") or ([private["range"]] if private.get("range") else [])]


def _all_of_it(private: dict[str, Any], length: float) -> bool:
    spans = ranges(private) or [[0.0, length]]
    return len(spans) == 1 and spans[0][0] <= 0.05 and spans[0][1] >= length - 0.15


def _covers_the_search(mine: dict[str, Any], theirs: dict[str, Any], kinds: set[str]) -> bool:
    """Whether what was looked for here takes in what was found there."""
    many = lambda v: {str(q).casefold() for q in ([v] if isinstance(v, str) else v or [])}  # noqa: E731
    what = many(mine.get("what"))
    faces = bool(mine.get("faces")) or bool(what & {"face", "faces"})
    if "face" in kinds and not faces or "word" in kinds and not many(theirs.get("words")) <= many(mine.get("words")) | many(mine.get("keep")):
        return False
    return not what or kinds - {"face", "word", "place"} <= what


def inherited(doc: Project, a: Asset) -> dict[str, Any]:
    """Words and faces that were looked for in relatives of a file, so that a search of this one looks for them too."""
    near = [p for q in alike(doc, a) for p in doc.assets.values() if p.id in (q.derived_from, q.take_of) or q.id in (p.derived_from, p.take_of)]
    words: list[str] = []
    for p in near:
        v = p.private.get("words")
        words += [w for w in ([v] if isinstance(v, str) else v or []) if w not in words]
    return {**({"words": words} if words else {}), **({"faces": True} if any(p.private.get("faces") or any(c.what == "face" for c in p.covers) for p in near) else {})}


def doubts(doc: Project, ids: set[str]) -> list[tuple[Asset, Asset, bool]]:
    """(file, relative, by hand) for every one of these files that would not be shown."""
    if not any(q.covers for q in doc.assets.values()):
        return []
    return [(a, *d) for i in sorted(ids) if (a := doc.assets.get(i)) and (d := doubt(doc, a))]


# --------------------------------------------------------------------------- reading


def picture(a: Asset, side: int | None = None, size: tuple[int, int] | None = None) -> np.ndarray:
    """A still as float RGBA, straight alpha. side: longest side at most. size: for a drawing (SVG), which has none of its own."""
    from ..render.covers import paint
    from .images import load_image

    a = need(a)
    if a.kind == "svg" or a.path.lower().endswith(".svg"):
        from ..render.shapes import render_svg, svg_size

        w, h = size or (a.width, a.height)
        if not (w and h):
            w, h = (round(v) for v in svg_size(Path(a.path)))
        k = 1.0 if size or side is None else side / max(w, h)
        im = render_svg(a.path, max(1, round(w * k)), max(1, round(h * k))).astype(np.float32) / 255
        im[..., :3] = np.clip(np.divide(im[..., :3], im[..., 3:], out=np.zeros_like(im[..., :3]), where=im[..., 3:] > 0), 0, 1)
        return paint(im, a.covers)
    if not a.covers:
        return load_image(a.path, side)
    im = paint(load_image(a.path), a.covers)  # before it is made smaller, so that nothing below the cover runs into its edge
    if side and max(im.shape[:2]) > side:
        import cv2

        k = side / max(im.shape[:2])
        im = cv2.resize(im, (max(1, round(im.shape[1] * k)), max(1, round(im.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return im


def upright(f: Any, a: Asset, reader: Any) -> np.ndarray:
    """A decoded frame as RGBA bytes the right way up, with its covers."""
    from ..render.covers import paint

    turn = int(getattr(f, "rotation", 0) or 0) % 360 or need(a).rotation % 360
    im = f.to_ndarray(format="rgba")
    im = np.ascontiguousarray(np.rot90(im, turn // 90)) if turn else im
    return paint(im, a.covers, float((f.pts or 0) - reader.start_pts) * float(reader.tb))


class Film:
    """Frames of a video in any order, upright, with their covers."""

    def __init__(self, a: Asset, cache: int = 4):
        from .decode import VideoReader

        self.a = need(a)
        self.reader = VideoReader(self.a.path, cache=cache)

    def frame(self, t: float) -> np.ndarray:
        """RGBA bytes of the frame that is on screen at t."""
        return upright(self.reader.frame(t), self.a, self.reader)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> Film:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def file(a: Asset) -> str:
    """The path for a program that opens the file itself: the original, or a copy with the covers drawn in."""
    from ..core.paths import cache_dir
    from ..render.covers import stamp

    a = need(a)
    if not a.covers:
        return a.path
    f = cache_dir("covered") / hashlib.sha1(f"{a.path}|{a.mtime}|{stamp(a.covers)}|2".encode()).hexdigest()[:24] / f"{Path(a.name or a.path).stem[:60] or a.id}{'.mov' if a.kind in ('video', 'matte') else '.png'}"
    if f.exists():
        return str(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{os.getpid()}-{f.name}")
    try:
        if a.kind in ("video", "matte"):
            from ..ai._vision_frames import write_picture
            from ..ai._vision_io import Source

            src = Source(a)
            write_picture(str(tmp), src, ((q.pts, q.dur, q.img) for q in src.frames(fmt="yuv")), 0.0, None, quality=94)
        else:
            from .images import save_image

            save_image(picture(a), str(tmp))
        tmp.replace(f)
    finally:
        tmp.unlink(missing_ok=True)
    return str(f)


def facts(a: Asset) -> dict[str, Any]:
    """What the look of a file depends on, for the key of a cache."""
    from ..render.covers import stamp

    return {"path": a.path, "mtime": a.mtime, **({"covers": stamp(a.covers)} if a.covers else {})}
