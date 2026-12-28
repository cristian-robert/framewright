"""Still image loading: EXIF orientation, ICC profiles, HEIC, RAW, PSD. Output is float32 RGBA, straight alpha, sRGB unless a wider space is asked for."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from . import icc as colour

_heif = False


def _pil() -> Any:
    global _heif
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 500_000_000
    if not _heif:
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        _heif = True
    return Image


def image_info(p: Path) -> tuple[int, int, bool, dict[str, Any]]:
    from .probe import RAW_EXT

    if p.suffix.lower() in RAW_EXT:
        rawpy = _rawpy()
        with rawpy.imread(str(p)) as raw:
            s = raw.sizes
            w, h = (s.iheight, s.iwidth) if s.flip in (5, 6) else (s.iwidth, s.iheight)
        return w, h, False, {"raw": True}
    if p.suffix.lower() in {".exr", ".hdr"}:
        im = load_image(str(p))
        return im.shape[1], im.shape[0], False, {"hdr": True}
    Image = _pil()
    try:
        with Image.open(p) as im:
            w, h = im.size
            ex = im.getexif()
            if ex.get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
            info: dict[str, Any] = {"mode": im.mode, "format": im.format}
            for tag, name in ((271, "make"), (272, "model"), (306, "taken")):
                if ex.get(tag):
                    info[name] = str(ex[tag]).strip("\x00 ")
            return w, h, im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info, info
    except Exception as e:
        raise UserError(f"Cannot read image {p}: {e}") from None


def _rawpy() -> Any:
    try:
        import rawpy
    except ImportError:
        raise UserError("RAW photos need rawpy", "Run: ./setup.sh extras") from None
    return rawpy


def colour_of(path: Path) -> tuple[str | None, str]:
    """The colour space a photo is stored in (None = something else, wider than sRGB as far as anyone knows) and its description."""
    from .probe import RAW_EXT

    ext = path.suffix.lower()
    if ext in RAW_EXT:
        return None, "camera raw"
    if ext in {".exr", ".hdr", ".psd", ".psb"}:
        return "srgb", "sRGB"
    try:
        with _pil().open(path) as im:
            icc, mode, nclx = im.info.get("icc_profile"), im.mode, im.info.get("nclx_profile")
    except Exception as e:
        raise UserError(f"Cannot read image {path}: {e}") from None
    if not icc:
        p3 = isinstance(nclx, dict) and int(nclx.get("color_primaries") or 0) == 12  # HEIC files may name their colours by number
        return ("p3", "Display P3") if p3 else ("srgb", "no profile, taken as sRGB")
    if mode not in ("RGB", "RGBA"):
        return (None if mode == "CMYK" else "srgb"), colour.description(icc)
    m = colour.matrix_profile(icc)
    return (m.space if m else None), colour.description(icc)


def _deep(im: Any, path: Path) -> np.ndarray | None:
    """RGB(A) with 16 bits per channel as floats; Pillow would cut it to 8."""
    if im.format == "PNG":
        if not (im.tile and "16B" in str(im.tile[0][3])) or im.mode not in ("RGB", "RGBA"):
            return None
    elif im.format == "TIFF":
        tag = im.tag_v2
        if set(tag.get(258, (8,))) != {16} or tag.get(262) != 2 or set(tag.get(339, (1,))) != {1} or tag.get(284, 1) != 1:
            return None
    else:
        return None
    import cv2

    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16 or a.ndim != 3:
        return None
    out = np.ones((*a.shape[:2], 4), np.float32)
    out[..., : a.shape[2]] = a[..., [2, 1, 0, 3][: a.shape[2]]].astype(np.float32) / 65535
    turn = im.getexif().get(274, 1)
    if turn in (5, 6, 7, 8):
        out = np.swapaxes(out, 0, 1)
    if turn in (2, 3, 6, 7):
        out = out[:, ::-1]
    if turn in (3, 4, 7, 8):
        out = out[::-1]
    return np.ascontiguousarray(out)


def load_photo(path: str, space: str = "srgb") -> np.ndarray:
    """Like load_image, with all 16 bits of a deep file and the colours in ``space`` (media.icc). In sRGB, colours that do not
    fit are cut off; in a wider space they are kept, even beyond 0..1."""
    from .probe import RAW_EXT

    p = Path(path)
    ext = p.suffix.lower()
    if ext in RAW_EXT:
        return load_raw(path, space=space)
    if ext in {".exr", ".hdr", ".psd", ".psb"}:
        return colour.convert(load_image(path), "srgb", space)
    try:
        im = _pil().open(p)
        icc, nclx = im.info.get("icc_profile"), im.info.get("nclx_profile")
        a = _deep(im, p)
        if a is None and im.mode not in ("RGB", "RGBA", "CMYK"):
            return colour.convert(load_image(path), "srgb", space)
        if a is None:
            from PIL import ImageCms, ImageOps

            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode == "CMYK":
                adobe = colour.profile("adobe_rgb")
                try:
                    im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.ImageCmsProfile(io.BytesIO(adobe)), renderingIntent=1, outputMode="RGB", flags=ImageCms.Flags.BLACKPOINTCOMPENSATION) if icc else im.convert("RGB")
                    icc = adobe if icc else None
                except ImageCms.PyCMSError:
                    return colour.convert(load_image(path), "srgb", space)
            a = np.asarray(im.convert("RGBA"), np.float32) / 255
    except UserError:
        raise
    except Exception as e:
        raise UserError(f"Cannot read image {p}: {e}") from None
    m = colour.matrix_profile(icc) if icc else None
    if m is None:
        if icc and "sRGB" not in colour.description(icc):  # a profile made of tables: let the colour engine do it
            return colour.convert(load_image(path), "srgb", space)
        if isinstance(nclx, dict) and int(nclx.get("color_primaries") or 0) == 12:
            m = colour.matrix_profile(colour.profile("p3"))
    if m is not None and not (m.space == "srgb" and space == "srgb"):
        rgb = colour.decode(a[..., :3], m, space)
        a = np.concatenate([np.clip(rgb, 0, 1) if space == "srgb" else rgb, a[..., 3:]], -1)
    elif m is None or m.space == "srgb":
        a = colour.convert(a, "srgb", space)
    return a


_RAW_SPACES = {"srgb": "sRGB", "p3": "P3D65", "adobe_rgb": "Adobe", "rec2020": "Rec2020"}


def load_raw(path: str, exposure: float = 0.0, temp: float | None = None, half: bool = False, space: str = "srgb") -> np.ndarray:
    rawpy = _rawpy()
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            use_camera_wb=temp is None, output_bps=16, no_auto_bright=True, half_size=half, bright=1.0, gamma=(2.222, 4.5), output_color=rawpy.ColorSpace[_RAW_SPACES[space]],
            exp_shift=2.0**exposure if exposure else None, highlight_mode=rawpy.HighlightMode.Blend,
        )  # fmt: skip
    out = np.ones((*rgb.shape[:2], 4), np.float32)
    out[..., :3] = rgb.astype(np.float32) / 65535
    return out


def load_image(path: str, max_side: int | None = None) -> np.ndarray:
    from .probe import RAW_EXT

    p = Path(path)
    ext = p.suffix.lower()
    if ext in RAW_EXT:
        return load_raw(path)
    if ext in {".exr", ".hdr"}:
        import os

        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2

        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None:
            raise UserError(f"Cannot read {path}")
        rgb = np.clip(im[..., 2::-1] if im.ndim == 3 else np.repeat(im[..., None], 3, 2), 0, None).astype(np.float32)
        out = np.ones((*rgb.shape[:2], 4), np.float32)
        out[..., :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)
        return out
    if ext in {".psd", ".psb"}:
        try:
            from psd_tools import PSDImage
        except ImportError:
            raise UserError("PSD files need psd-tools", "Run: ./setup.sh extras") from None
        im = PSDImage.open(p).composite().convert("RGBA")
        return np.asarray(im, np.float32) / 255
    Image = _pil()
    from PIL import ImageCms, ImageOps

    try:
        im = Image.open(p)
        im.load()
    except Exception as e:
        raise UserError(f"Cannot read image {p}: {e}") from None
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, np.float32) / 65535
        a = np.repeat(a[..., None], 4, 2)
        a[..., 3] = 1
        return a
    if icc and im.mode in ("RGB", "RGBA", "CMYK", "L"):
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            if "sRGB" not in ImageCms.getProfileDescription(src):
                alpha = im.getchannel("A") if im.mode == "RGBA" else None
                base = im.convert("RGB") if im.mode in ("RGBA", "L") else im
                im = ImageCms.profileToProfile(base, src, ImageCms.createProfile("sRGB"), outputMode="RGB") or base
                if alpha is not None:
                    im.putalpha(alpha)
        except ImageCms.PyCMSError:
            pass
    im = im.convert("RGBA")
    if max_side and max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255


def save_image(rgba: np.ndarray, path: str, quality: int = 92, *, bits: int = 8, metadata: bool = True, dpi: int | None = None) -> str:
    """Write float RGBA (straight alpha, 0..1) to any still format, tagged sRGB."""
    Image = _pil()
    from PIL import ImageCms

    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    a = np.clip(np.nan_to_num(rgba), 0, 1)
    if bits == 16 and ext in {".png", ".tif", ".tiff"}:
        import cv2

        u = (a * 65535 + 0.5).astype(np.uint16)
        u = u[..., [2, 1, 0, 3]] if a[..., 3].min() < 1 else u[..., 2::-1]
        cv2.imwrite(str(p), u)
        return str(p)
    im = Image.fromarray((a * 255 + 0.5).astype(np.uint8), "RGBA")
    if ext in {".jpg", ".jpeg", ".bmp"} or a[..., 3].min() >= 0.999:
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    kw: dict[str, Any] = {}
    if metadata:
        kw["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    if dpi:
        kw["dpi"] = (dpi, dpi)
    if ext in {".jpg", ".jpeg"}:
        kw |= {"quality": quality, "subsampling": 0 if quality >= 90 else 2, "optimize": True, "progressive": True}
    elif ext == ".webp":
        kw |= {"quality": quality, "lossless": quality >= 100, "method": 5}
    elif ext in {".heic", ".heif", ".avif"}:
        kw |= {"quality": quality}
    elif ext == ".png":
        kw |= {"compress_level": 6}
    elif ext not in {".tif", ".tiff", ".bmp", ".gif", ".pdf", ".jp2"}:
        raise UserError(f"Cannot write {ext or 'a file without extension'}", "Use .png .jpg .webp .heic .avif .tiff .bmp .gif .pdf")
    try:
        im.save(p, **kw)
    except (KeyError, ValueError, OSError) as e:
        raise UserError(f"Could not save {p}: {e}") from None
    return str(p)
