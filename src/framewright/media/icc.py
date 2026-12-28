"""Colour spaces of still images: reading ICC profiles, exact conversion between RGB spaces, finding printer profiles.

Between steps a picture is float RGB with the sRGB curve on the primaries of one of the SPACES. Numbers outside 0..1 are colours
that the space cannot hold; they survive a conversion and are cut only when a file is written.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError

Curve = Callable[[np.ndarray], np.ndarray]
SYSTEM = Path("/System/Library/ColorSync/Profiles")
FOLDERS = (SYSTEM, Path("/Library/ColorSync/Profiles"), Path("/Library/ColorSync/Profiles/Recommended"), Path("/Library/Application Support/Adobe/Color/Profiles"), Path("/Library/Application Support/Adobe/Color/Profiles/Recommended"), Path("~/Library/ColorSync/Profiles").expanduser())
D50 = np.array([0.9642, 1.0, 0.8249])
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])  # OKLab
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_BRAD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def _matrix(xy: tuple[float, ...], white: tuple[float, float]) -> np.ndarray:
    """RGB -> XYZ seen under D50, as ICC profiles store it."""
    m = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in zip(xy[::2], xy[1::2])]).T
    w = np.array([white[0] / white[1], 1.0, (1 - white[0] - white[1]) / white[1]])
    m = m * np.linalg.solve(m, w)
    k = (_BRAD @ D50) / (_BRAD @ w)
    return np.linalg.inv(_BRAD) @ np.diag(k) @ _BRAD @ m


def srgb_dec(c: np.ndarray) -> np.ndarray:
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def srgb_enc(c: np.ndarray) -> np.ndarray:
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)


def _power_enc(g: float) -> Curve:
    return lambda c: np.sign(c) * np.power(np.abs(c), 1 / g)


def _romm_enc(c: np.ndarray) -> np.ndarray:
    a = np.abs(c)
    return np.sign(c) * np.where(a < 1 / 512, a * 16, np.power(a, 1 / 1.8))


@dataclass(frozen=True)
class Space:
    name: str
    m: np.ndarray  # linear RGB -> XYZ D50
    enc: Curve  # curve of the file format
    file: str = ""  # its profile on macOS


_D65 = (0.3127, 0.3290)
SPACES = {
    "srgb": Space("sRGB", _matrix((0.64, 0.33, 0.30, 0.60, 0.15, 0.06), _D65), srgb_enc),
    "p3": Space("Display P3", _matrix((0.68, 0.32, 0.265, 0.69, 0.15, 0.06), _D65), srgb_enc, "Display P3.icc"),
    "adobe_rgb": Space("Adobe RGB (1998)", _matrix((0.64, 0.33, 0.21, 0.71, 0.15, 0.06), _D65), _power_enc(563 / 256), "AdobeRGB1998.icc"),
    "rec2020": Space("Rec. 2020", _matrix((0.708, 0.292, 0.170, 0.797, 0.131, 0.046), _D65), srgb_enc),  # working space only, for sources wider than the ones above
    "prophoto": Space("ProPhoto RGB", _matrix((0.734699, 0.265301, 0.159597, 0.840403, 0.036598, 0.000105), (0.9642 / 2.7891, 1 / 2.7891)), _romm_enc, "ROMM RGB.icc"),
}  # fmt: skip
SIZE = {"srgb": 0, "p3": 1, "adobe_rgb": 1, "rec2020": 2, "prophoto": 3}


@lru_cache(64)
def between(a: str, b: str) -> np.ndarray:
    """Linear RGB of space a -> linear RGB of space b."""
    return (np.linalg.inv(SPACES[b].m) @ SPACES[a].m).astype(np.float32)


def _rows(a: np.ndarray, fn: Curve) -> np.ndarray:
    """Runs a pixel function in strips, which keeps the memory of large pictures in bounds."""
    if a.ndim != 3:
        return np.asarray(fn(a), np.float32)
    out = np.empty(a.shape, np.float32)
    for y in range(0, a.shape[0], 256):
        out[y : y + 256] = fn(a[y : y + 256])
    return out


def convert(rgb: np.ndarray, a: str, b: str) -> np.ndarray:
    """Between working spaces, both with the sRGB curve. A fourth channel is kept."""
    if a == b:
        return rgb
    m = between(a, b).T
    out = _rows(rgb[..., :3], lambda x: srgb_enc(srgb_dec(x) @ m))
    return np.concatenate([out, rgb[..., 3:]], -1) if rgb.shape[-1] > 3 else out


VISIBLE = 0.02  # OKLab distance that people just notice


def to_file(rgb: np.ndarray, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """Working picture -> the numbers a file in space b holds, and which pixels visibly change because they do not fit."""
    bad = np.zeros(rgb.shape[:-1], bool)
    if a == b == "srgb":
        return np.clip(rgb, 0, 1), bad
    m, enc, seen = between(a, b).T, SPACES[b].enc, (_M1 @ between(b, "srgb")).T
    out = np.empty(rgb.shape, np.float32)
    for y in range(0, rgb.shape[0], 256):
        x = srgb_dec(np.clip(rgb[y : y + 256], 0, 1) if a == "srgb" else np.minimum(rgb[y : y + 256], 1)) @ m
        cut = np.clip(x, 0, 1)
        out[y : y + 256] = enc(cut)
        over = (x.min(-1) < -1e-4) | (x.max(-1) > 1.0001)
        if over.any():
            far = np.linalg.norm((np.cbrt(x[over] @ seen) - np.cbrt(cut[over] @ seen)) @ _M2.T, axis=-1)
            bad[y : y + 256][over] = (far > VISIBLE) & (cut[over].max(-1) > 0.005)
    return out, bad


@lru_cache(8)
def profile(space: str) -> bytes:
    """The ICC profile that belongs into a file of this space."""
    s = SPACES[space]
    if space == "srgb":
        from PIL import ImageCms

        return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    f = SYSTEM / s.file
    if not s.file or not f.is_file():
        raise UserError(f"The ICC profile of {s.name} is missing on this computer", f"macOS keeps it at {f}")
    return f.read_bytes()


# --------------------------------------------------------------------------- reading profiles


def tags(icc: bytes) -> dict[str, bytes]:
    if len(icc) < 132 or icc[36:40] != b"acsp":
        return {}
    out = {}
    for i in range(min(100, struct.unpack(">I", icc[128:132])[0])):
        s, o, n = struct.unpack(">4sII", icc[132 + 12 * i : 144 + 12 * i])
        out[s.decode("latin1")] = icc[o : o + n]
    return out


def _curve(t: bytes) -> Curve | None:
    """Decoding function of a curv or para tag."""
    if t[:4] == b"curv":
        n = struct.unpack(">I", t[8:12])[0]
        if n == 0:
            return lambda c: c
        v = np.frombuffer(t[12 : 12 + 2 * n], ">u2")
        if n == 1:
            g = float(v[0]) / 256
            return lambda c: np.power(np.maximum(c, 0), g)
        x, y = np.linspace(0, 1, n), v.astype(np.float64) / 65535
        return lambda c: np.interp(c, x, y)
    if t[:4] == b"para":
        kind = struct.unpack(">H", t[8:10])[0]
        n = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(kind)
        if n is None:
            return None
        q = [v / 65536 for v in struct.unpack(f">{n}i", t[12 : 12 + 4 * n])]
        g, a, b, c0, d, e, f = (q + [0.0] * 7)[:7]
        if kind == 0:
            return lambda c: np.power(np.maximum(c, 0), g)
        if kind in (1, 2):
            low = c0 if kind == 2 else 0.0
            return lambda c: np.where(c >= -b / a, np.power(np.maximum(a * c + b, 0), g) + low, low)
        return lambda c: np.where(c >= d, np.power(np.maximum(a * c + b, 0), g) + e, c0 * c + f)
    return None


def description(icc: bytes) -> str:
    from PIL import ImageCms

    try:
        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    except (ImageCms.PyCMSError, OSError):
        return "unreadable profile"


@dataclass(frozen=True)
class Matrix:
    """An RGB profile that is three primaries and three curves."""

    m: np.ndarray
    dec: tuple[Curve, Curve, Curve]
    space: str | None  # the space of SPACES it describes


def matrix_profile(icc: bytes) -> Matrix | None:
    """None for profiles made of tables (printers, scanners) and for other colour models."""
    t = tags(icc)
    if icc[16:20] != b"RGB " or "A2B0" in t or not all(k in t for k in ("rXYZ", "gXYZ", "bXYZ", "rTRC", "gTRC", "bTRC")):
        return None
    m = np.array([[v / 65536 for v in struct.unpack(">3i", t[k][8:20])] for k in ("rXYZ", "gXYZ", "bXYZ")]).T
    dec = [_curve(t[k]) for k in ("rTRC", "gTRC", "bTRC")]
    if any(d is None for d in dec):
        return None
    grey = np.array([0.18, 0.5, 0.8])
    near = [k for k, s in SPACES.items() if np.abs(s.m - m).max() < 0.004 and (k == "rec2020" or np.abs(dec[1](s.enc(grey)) - grey).max() < 0.02)]  # type: ignore[misc]
    return Matrix(m, (dec[0], dec[1], dec[2]), near[0] if near else None)  # type: ignore[arg-type]


def decode(px: np.ndarray, p: Matrix, space: str) -> np.ndarray:
    """File numbers 0..1 in the space of a profile -> working picture in ``space``, nothing cut off."""
    m = (np.linalg.inv(SPACES[space].m) @ p.m).astype(np.float32).T
    if p.space == space and SPACES[space].enc is srgb_enc and space != "rec2020":
        return np.asarray(px, np.float32)
    return _rows(px, lambda q: srgb_enc(np.stack([p.dec[i](q[..., i]) for i in range(3)], -1).astype(np.float32) @ m))


def working(source: str | None, wanted: str) -> str:
    """Where to do the edits: the smaller of what the file holds and what is asked for. Effects expect ordinary colours, so never wider than Rec. 2020."""
    s = source or "rec2020"
    if wanted in ("source", "cmyk") or SIZE[s] < SIZE[wanted]:
        return "rec2020" if s == "prophoto" else s
    return "rec2020" if wanted == "prophoto" else wanted


# --------------------------------------------------------------------------- printer and other installed profiles

SHORT = {
    "fogra39": "CoatedFOGRA39", "fogra27": "CoatedFOGRA27", "fogra29": "UncoatedFOGRA29", "coated": "CoatedFOGRA39", "uncoated": "UncoatedFOGRA29", "swop": "USWebCoatedSWOP", "gracol": "CoatedGRACoL2006",
    "japan": "JapanColor2001Coated", "newspaper": "USNewsprintSNAP2007", "generic": "Generic CMYK Profile",
}  # fmt: skip


def installed() -> dict[str, tuple[Path, str]]:
    """File stem -> (path, colour model) of the profiles on this Mac."""
    out: dict[str, tuple[Path, str]] = {}
    for d in FOLDERS:
        for f in sorted(d.iterdir()) if d.is_dir() else []:
            if f.suffix.lower() in (".icc", ".icm") and f.stem not in out:
                with f.open("rb") as h:
                    head = h.read(40)
                if head[36:40] == b"acsp":
                    out[f.stem] = (f, head[16:20].decode("latin1").strip())
    return out


def find(name: str | None, model: str | None = "CMYK") -> tuple[bytes, str]:
    """A profile by path, file name or short name. Without a name: the usual one for European offset printing, if it is there."""
    have = installed()
    if not name:
        name = "CoatedFOGRA39" if "CoatedFOGRA39" in have else "Generic CMYK Profile"
    f = Path(name).expanduser()
    squash = lambda s: "".join(c for c in s.lower() if c.isalnum())
    if not f.is_file():
        want = squash(SHORT.get(squash(name), f.stem if f.suffix.lower() in (".icc", ".icm") else name))
        hit = next((p for k, (p, _) in have.items() if squash(k) == want), None)
        if hit is None:
            names = [k for k, (_, m) in have.items() if model is None or m == model]
            raise UserError(f"No ICC profile {name!r} on this computer", f"Installed: {', '.join(names[:40]) or 'none'}. A path to an .icc file works too")
        f = hit
    icc = f.read_bytes()
    if icc[36:40] != b"acsp":
        raise UserError(f"{f.name} is not an ICC profile")
    kind = icc[16:20].decode("latin1").strip()
    if model and kind != model:
        raise UserError(f"{f.name} is a profile for {kind}, not {model}")
    return icc, description(icc)


INTENTS = {"perceptual": 0, "relative": 1, "saturation": 2, "absolute": 3}


@lru_cache(16)
def _transform(a: bytes, b: bytes, mode_a: str, mode_b: str, intent: str) -> Any:
    from PIL import ImageCms

    flags = ImageCms.Flags.BLACKPOINTCOMPENSATION if intent != "absolute" else ImageCms.Flags.NONE
    try:
        return ImageCms.buildTransform(io.BytesIO(a), io.BytesIO(b), mode_a, mode_b, INTENTS[intent], flags)
    except ImageCms.PyCMSError as e:
        raise UserError(f"The profile cannot be used: {e}") from None


def dithered(x: np.ndarray, seed: int = 7) -> np.ndarray:
    """0..1 -> 8 bits, with a little noise so that skies stay free of bands."""
    rng = np.random.default_rng(seed)
    out = np.empty(x.shape, np.uint8)
    for y in range(0, x.shape[0], 512):
        q = x[y : y + 512] * 255
        flat = (q > 0.5) & (q < 254.5)
        out[y : y + 512] = np.clip(q + np.where(flat, rng.random(q.shape[:2], np.float32)[..., None] - 0.5, 0) * 0.7 + 0.5, 0, 255).astype(np.uint8)
    return out


def to_ink(rgb: np.ndarray, space: str, icc: bytes, intent: str) -> Any:
    """Working picture -> a PIL picture in the colour model of a printer profile."""
    from PIL import Image

    x, _ = to_file(rgb[..., :3], space, "adobe_rgb")
    mode = {b"CMYK": "CMYK", b"RGB ": "RGB", b"GRAY": "L"}.get(icc[16:20])
    if mode is None:
        raise UserError(f"Profiles for {icc[16:20].decode('latin1').strip()} are not supported", "Use a CMYK, RGB or grey profile")
    return _transform(profile("adobe_rgb"), icc, "RGB", mode, intent).apply(Image.fromarray(dithered(x)))


def proof(rgb: np.ndarray, space: str, icc: bytes, intent: str, paper: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """How a picture will look through a printer profile (in the same working space), and how far each colour moves (OKLab distance)."""
    from PIL import Image

    x, _ = to_file(rgb[..., :3], space, "adobe_rgb")
    u = Image.fromarray((x * 255 + 0.5).astype(np.uint8))
    mode = {b"CMYK": "CMYK", b"RGB ": "RGB", b"GRAY": "L"}.get(icc[16:20])
    if mode is None:
        raise UserError(f"Profiles for {icc[16:20].decode('latin1').strip()} are not supported", "Use a CMYK, RGB or grey profile")
    adobe = profile("adobe_rgb")
    ink = _transform(adobe, icc, "RGB", mode, intent).apply(u)
    dec = matrix_profile(adobe)
    assert dec is not None
    back = lambda how: decode(np.asarray(_transform(icc, adobe, mode, "RGB", how).apply(ink), np.float32) / 255, dec, space)
    seen = back("relative")
    was = decode(np.asarray(u, np.float32) / 255, dec, space)
    d = np.concatenate([np.linalg.norm(oklab(was[y : y + 256], space) - oklab(seen[y : y + 256], space), axis=-1) for y in range(0, was.shape[0], 256)]).astype(np.float32)
    return (back("absolute") if paper else seen), d


def oklab(c: np.ndarray, space: str) -> np.ndarray:
    return np.cbrt(srgb_dec(c) @ (_M1 @ between(space, "srgb")).T) @ _M2.T
