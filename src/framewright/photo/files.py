"""Reading photos with their metadata and writing them back in any format, down to a size limit."""

from __future__ import annotations

import copy
import glob
import io
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.errors import UserError
from ..media import icc as colour
from ..media.images import _pil, colour_of, load_photo
from ..media.probe import IMAGE_EXT, RAW_EXT
from . import metadata
from .base import Pic, oklab, scale_to

if TYPE_CHECKING:
    from ..server.engine import Engine

READABLE = IMAGE_EXT | RAW_EXT | {".psd", ".psb", ".gif", ".jfif"}
FORMATS = {"jpg": ".jpg", "jpeg": ".jpg", "png": ".png", "webp": ".webp", "avif": ".avif", "heic": ".heic", "tiff": ".tif", "tif": ".tif", "bmp": ".bmp", "pdf": ".pdf", "gif": ".gif", "jp2": ".jp2"}
LOSSY = (".jpg", ".jpeg", ".webp", ".avif", ".heic", ".heif")


def expand(input: str | list[str]) -> tuple[list[Path], bool]:
    """Files behind a path, folder, glob or list, and whether the input can mean many files."""
    items = [input] if isinstance(input, str) else list(input)
    if not items or not all(str(s).strip() for s in items):
        raise UserError("photo needs an input file, folder or pattern")
    out: list[Path] = []
    many = len(items) > 1
    for s in items:
        q = Path(s).expanduser()
        if q.is_dir():
            many = True
            got = sorted(f for f in q.iterdir() if f.is_file() and f.suffix.lower() in READABLE and not f.name.startswith("."))
            if not got:
                raise UserError(f"No photos in {q}", f"Readable: {' '.join(sorted(READABLE))}")
            out += got
        elif q.exists():
            out.append(q)
        elif any(c in s for c in "*?["):
            many = True
            got = sorted(Path(f) for f in glob.glob(str(q), recursive=True) if Path(f).suffix.lower() in READABLE)
            if not got:
                raise UserError(f"Nothing matches {s}")
            out += got
        else:
            near = [f.name for f in q.parent.iterdir() if f.suffix.lower() in READABLE][:8] if q.parent.is_dir() else []
            raise UserError(f"File not found: {q}", f"Photos in that folder: {', '.join(near)}" if near else None)
    seen: dict[Path, None] = {}
    for f in out:
        seen.setdefault(f.resolve(), None)
    return list(seen), many


def read(eng: Engine, path: Path, want: str | None = None, space: str | None = None) -> Pic:
    """want: the colour space the result will be written in ("source" = the file's own); without it everything is sRGB.
    space: load into exactly this working space, for a second picture."""
    if not path.is_file():
        raise UserError(f"File not found: {path}")
    if path.suffix.lower() not in READABLE:
        raise UserError(f"{path.name} is not a photo", "For video files use the quick tool or a project")
    own, words = colour_of(path)
    space = space or (colour.working(own, want) if want else "srgb")
    p = Pic(eng, load_photo(str(path), space), path, space=space, source=words, own=own, meta=metadata.read(path))
    if path.suffix.lower() not in RAW_EXT | {".exr", ".hdr", ".psd", ".psb"}:
        try:
            with _pil().open(path) as im:
                p.exif = im.getexif()
                d = im.info.get("dpi")
                if d and d[0] and float(d[0]) > 1:
                    p.dpi = (float(d[0]), float(d[1]))
        except Exception:  # odd metadata must not stop the edit
            p.exif = None
    return p


def gps(p: Pic) -> bool:
    return p.meta is not None and p.meta.gps


def _metadata(p: Pic, o: dict[str, Any]) -> metadata.Meta:
    """What the new file will say about itself."""
    m = metadata.Meta() if o.get("strip") or p.meta is None else copy.deepcopy(p.meta)
    if o.get("no_place"):
        metadata.drop_place(m)
    metadata.change(m, o.get("meta") or {})
    return m


def rewrite(p: Pic, dest: Path, o: dict[str, Any]) -> dict[str, Any] | None:
    """A copy of the original with other metadata and exactly the same picture. None when the format does not allow it."""
    kinds = {".jpeg": ".jpg", ".tiff": ".tif"}
    ext = dest.suffix.lower()
    if ext not in metadata.HOLDS or kinds.get(ext, ext) != kinds.get(p.path.suffix.lower(), p.path.suffix.lower()):
        return None
    m = _metadata(p, o)
    if o.get("strip") and p.meta is not None and (turn := p.meta.exif.get(274)) and turn[2][:2] not in (b"\0\1", b"\1\0"):  # without it the copy would lie on its side
        m.exif[274] = turn if m.order == p.meta.order else (3, 1, turn[2][:2][::-1])
    try:
        data = metadata.put(p.path.read_bytes(), m, bool(o.get("strip")))
    except (UserError, struct.error, StopIteration):
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    _replace(dest, data)
    return _facts(dest, p.w, p.h, ["the picture itself was copied without saving it again"], None)


def _replace(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(f".{dest.name}.part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def target_space(p: Pic, o: dict[str, Any]) -> str:
    s = o.get("space") or "srgb"
    return (p.own or "p3") if s == "source" else s


def where(rgb: np.ndarray, bad: np.ndarray) -> str:
    """The hues of the marked pixels, most frequent first."""
    lab = oklab(np.clip(rgb[..., :3][bad][:: max(1, int(bad.sum()) // 200000)], 0, 1))
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    names = np.array(["pink", "red", "orange", "yellow", "green", "cyan", "blue", "violet", "pink"])
    n, c = np.unique(names[np.searchsorted([12, 40, 75, 125, 175, 235, 285, 330], hue)], return_counts=True)
    return ", ".join(str(x) for x in n[np.argsort(-c)] if c[n == x][0] > 0.12 * c.sum())


def save(p: Pic, a: np.ndarray, dest: Path, o: dict[str, Any]) -> dict[str, Any]:
    """Write and report. o: quality, max_kb, bits, dpi, matte (colour behind transparency), lossless, space, profile, intent;
    strip, no_place, meta (what the file says about itself)."""
    Image = _pil()
    ext = dest.suffix.lower()
    if ext not in FORMATS.values() and ext not in (".jpeg", ".tiff", ".heif"):
        raise UserError(f"Cannot write {ext or 'a file without an extension'}", f"Formats: {', '.join(sorted(set(FORMATS)))}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, w = a.shape[:2]
    lim = {".jpg": 65500, ".jpeg": 65500, ".webp": 16383, ".avif": 65535, ".heic": 16384}.get(ext)
    if lim and max(w, h) > lim:
        raise UserError(f"{ext[1:].upper()} files end at {lim} px a side and the picture is {w}x{h}", "Resize it, or write .png or .tif")
    a = np.clip(np.nan_to_num(a), 0, 1) if p.space == "srgb" else np.nan_to_num(a)
    alpha = bool(a[..., 3].min() < 0.999)
    notes = []
    if alpha and ext in (".jpg", ".jpeg", ".bmp", ".pdf", ".jp2"):
        c = p.ink(o.get("matte") or "#FFFFFF")[:3]
        a = np.dstack([a[..., :3] * a[..., 3:] + c * (1 - a[..., 3:]), np.ones((h, w), np.float32)])
        alpha = False
        notes.append(f"{ext[1:].upper()} has no transparency: it was filled with {o.get('matte') or 'white'}")
    dpi = o.get("dpi") or (p.dpi[0] if p.dpi else None)
    space = target_space(p, o)
    more: dict[str, Any] = {}
    plain = ext in (".bmp", ".gif", ".pdf", ".jp2")
    if plain and space != "srgb":
        raise UserError(f"{ext[1:].upper()} files cannot carry the profile that {space} needs", "Use .tif, .jpg, .png, .webp, .heic or .avif")
    meta = _metadata(p, o)
    metadata.renew(meta, w, h, dpi, space)
    if plain and o.get("meta"):
        notes.append(f"{ext[1:].upper()} files hold no title, creator or keywords")
    if p.own not in ("srgb", None) and not o.get("space"):
        notes.append(f"the photo is {p.source} and this file is sRGB; convert with color_space \"source\" keeps its stronger colours")
    bits = int(o.get("bits") or (16 if space == "prophoto" else 8))
    if bits == 16 and ext not in (".png", ".tif", ".tiff"):
        raise UserError("16 bits need .png or .tif" + (", and ProPhoto needs 16 bits" if space == "prophoto" else ""))
    if space == "cmyk":
        if ext not in (".jpg", ".jpeg", ".tif", ".tiff"):
            raise UserError(f"CMYK goes into .tif or .jpg, not {ext}")
        if bits == 16:
            raise UserError("CMYK files are written with 8 bits", "Leave bits out")
        icc, name = colour.find(o.get("profile"))
        im = colour.to_ink(a, p.space, icc, o.get("intent") or "relative")
        ink = np.asarray(im).reshape(-1, 4)[:: max(1, w * h // 500000)].astype(np.float32).sum(1) / 2.55
        more = {"color_space": f"CMYK, {name}", "ink": f"{np.percentile(ink, 99.9):.0f}% at the darkest places"}
    else:
        rgb, bad = colour.to_file(a[..., :3], p.space, space)
        icc = colour.profile(space)
        if space != "srgb" or p.space != "srgb":
            more = {"color_space": colour.SPACES[space].name}
        if float(bad.mean()) > 0.0005:
            more["out_of_gamut"] = f"{bad.mean() * 100:.1f}% of the picture did not fit into {colour.SPACES[space].name} and was cut to it, mostly {where(p.shown(a), bad)}"
        a = np.dstack([rgb, a[..., 3]])
        if bits == 16:
            _write16(a, dest, alpha, icc, meta, dpi)
            return _facts(dest, w, h, notes, None) | more
        u = colour.dithered(a[..., : 4 if alpha else 3])  # noise keeps skies free of bands at 8 bits
        if alpha:
            u[..., 3] = (a[..., 3] * 255 + 0.5).astype(np.uint8)
        im = Image.fromarray(u, "RGBA" if alpha else "RGB")
    quality = int(o.get("quality") or (92 if ext in (".jpg", ".jpeg") else 88 if ext == ".webp" else 80))

    def enc(im: Any, q: int, small: bool = False) -> bytes:
        kw: dict[str, Any] = {} if plain else {"icc_profile": icc}
        if not plain and ext not in metadata.HOLDS:
            meta.exif.pop(274, None)  # with an orientation inside, Pillow rewrites the block and loses every letter beyond ASCII
            kw |= {k: v for k, v in (("exif", metadata.exif_bytes(meta)), ("xmp", metadata.xmp_bytes(meta))) if v}
        if dpi and ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
            kw["dpi"] = (dpi, dpi)
        if ext == ".pdf":
            kw["resolution"] = float(dpi or 300)
        if ext in (".jpg", ".jpeg"):
            kw |= {"quality": q, "subsampling": 0 if q >= 88 else 2, "optimize": True, "progressive": True}
        elif ext == ".webp":
            kw |= {"quality": q, "lossless": bool(o.get("lossless")) or q >= 100, "method": 5}
        elif ext in (".avif", ".heic", ".heif"):
            kw |= {"quality": q}
        elif ext == ".png":
            kw |= {"optimize": True} if small else {"compress_level": 6}
        elif ext in (".tif", ".tiff"):
            kw |= {"compression": "tiff_lzw"}
        b = io.BytesIO()
        fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF", ".heic": "HEIF", ".heif": "HEIF", ".jp2": "JPEG2000"}.get(ext, ext[1:].upper())
        try:
            im.save(b, fmt, **kw)
        except (KeyError, ValueError, OSError) as e:
            raise UserError(f"Could not write {dest.name}: {e}") from None
        return metadata.put(b.getvalue(), meta) if meta and ext in metadata.HOLDS else b.getvalue()

    used: int | None = quality if ext in LOSSY else None
    data = enc(im, quality)
    cap = float(o.get("max_kb") or 0) * 1000
    if cap and len(data) > cap:
        data, used, size = _fit(im, enc, cap, quality, ext)
        if size != (w, h):
            notes.append(f"reduced from {w}x{h} to {size[0]}x{size[1]} to fit {cap / 1000:.0f} KB")
            w, h = size
        if len(data) > cap:
            notes.append(f"{cap / 1000:.0f} KB could not be reached")
    _replace(dest, data)
    return _facts(dest, w, h, notes, used) | more


def _fit(im: Any, enc: Any, cap: float, quality: int, ext: str) -> tuple[bytes, int | None, tuple[int, int]]:
    """Best quality under the limit; when that would look bad, fewer pixels instead."""
    Image = _pil()
    floor = 58 if ext in (".jpg", ".jpeg") else 50 if ext == ".webp" else 38
    cur = im
    data = b""
    for _ in range(12):
        if ext in LOSSY:
            lo, hi, best = floor, quality, None
            data = enc(cur, lo)
            if len(data) <= cap:
                best = (data, lo)
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    data = enc(cur, mid)
                    if len(data) <= cap:
                        lo, best = mid, (data, mid)
                    else:
                        hi = mid
            if best:
                return best[0], best[1], cur.size
            over_ = len(data) / cap
        else:
            data = enc(cur, quality, True)
            if len(data) > cap and ext == ".png":
                pal = cur.quantize(256, method=Image.Quantize.FASTOCTREE if cur.mode == "RGBA" else Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
                data = enc(pal, quality, True)
            if len(data) <= cap or min(cur.size) < 32:
                return data, None, cur.size
            over_ = len(data) / cap
        f = max(0.4, min(0.92, over_**-0.55))
        w, h = max(16, round(cur.width * f)), max(16, round(cur.height * f))
        cur = im.resize((w, h), Image.Resampling.LANCZOS)
    return data, None, cur.size


def _write16(a: np.ndarray, dest: Path, alpha: bool, icc: bytes, meta: metadata.Meta, dpi: float | None) -> None:
    import cv2

    u = (a * 65535 + 0.5).astype(np.uint16)
    u = np.ascontiguousarray(u[..., [2, 1, 0, 3]] if alpha else u[..., 2::-1])
    ok, buf = cv2.imencode(".png" if dest.suffix.lower() == ".png" else ".tif", u)
    if not ok:
        raise UserError(f"Could not write {dest.name}")
    b = buf.tobytes()
    # OpenCV leaves out profile and resolution: add them behind the header
    if dest.suffix.lower() == ".png":
        chunk = lambda n, d: struct.pack(">I", len(d)) + n + d + struct.pack(">I", zlib.crc32(n + d))
        extra = chunk(b"iCCP", b"icc\0\0" + zlib.compress(icc))
        if dpi:
            extra += chunk(b"pHYs", struct.pack(">IIB", round(dpi / 0.0254), round(dpi / 0.0254), 1))
        b = b[:33] + extra + b[33:]
    else:
        b = metadata.with_profile(b, icc, dpi)
    _replace(dest, metadata.put(b, meta) if meta else b)


def _facts(dest: Path, w: int, h: int, notes: list[str], quality: int | None) -> dict[str, Any]:
    with _pil().open(dest) if dest.suffix.lower() != ".pdf" else _Null() as im:
        if im is not None:
            w, h = im.size
    d: dict[str, Any] = {"path": str(dest), "size": f"{w}x{h}", "kb": round(dest.stat().st_size / 1000, 1)}
    if quality is not None:
        d["quality"] = quality
    if notes:
        d["notes"] = notes
    return d


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: object) -> None:
        return None


def shrink_for(a: np.ndarray, side: int) -> np.ndarray:
    h, w = a.shape[:2]
    f = side / max(w, h)
    return a if f >= 1 else scale_to(a, max(1, round(w * f)), max(1, round(h * f)))


def seen(p: Pic, side: int) -> np.ndarray:
    """The picture as it is now, small and in sRGB, for looking at. A CMYK file is shown the way it will print."""
    a = shrink_for(p.a, side)
    if p.out.get("space") == "cmyk":
        icc, _ = colour.find(p.out.get("profile"))
        a = np.dstack([colour.proof(a, p.space, icc, p.out.get("intent") or "relative")[0], a[..., 3]])
    return p.shown(a)
