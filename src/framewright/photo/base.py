"""The picture being edited, and the GPU as the photo steps use it.

Pixels are float32 [h, w, 4], straight alpha, gamma-encoded sRGB; values above 1 are kept until the file is written.
When a wide-gamut file is asked for, ``Pic.space`` names wider primaries (media.icc) and the same numbers mean stronger colours:
steps work as usual, but a colour or a second picture that a step brings in goes through ``Pic.ink`` or ``Pic.into``.
Lengths in "px" follow one rule everywhere: they are meant for a picture whose short side is 1080 and scale with the real one,
so a recipe looks the same on a phone photo and on a 60 megapixel file.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..core.color import parse_color
from ..core.errors import UserError
from ..core.model import Asset, Clip, Effect, Project, Sequence, Track
from ..media import icc

if TYPE_CHECKING:
    from ..render.compositor import Renderer
    from ..render.gl import Target
    from ..server.engine import Engine

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
REF = 1080.0  # short side that "px" values are written for
GPU_PIXELS = 90_000_000  # larger pictures go through the GPU in tiles

_renderers: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def gpu(eng: Engine, fn: Callable[[Renderer], Any]) -> Any:
    """Run ``fn(renderer)`` on the GPU thread with a renderer of our own, so open projects keep their caches."""

    def go() -> Any:
        from ..render.compositor import Renderer
        from ..render.gl import GPU, ShaderError

        if eng._gpu is None:
            eng._gpu = GPU()
        r = _renderers.get(eng)
        if r is None:
            r = _renderers[eng] = Renderer(eng._gpu, Project(id="_photo", name="photo"), readers=2)
        r.reg.load()
        r.gpu.end_frame()
        try:
            return fn(r)
        except ShaderError as e:
            raise UserError(f"Shader error: {str(e)[:600]}") from None
        finally:
            r.gpu.end_frame()
            r.set_doc(Project(id="_photo", name="photo"))

    return eng.on_gpu(go, timeout=1800)


def upload(r: Renderer, a: np.ndarray) -> Target:
    """Straight float picture -> premultiplied half-float target."""
    h, w = a.shape[:2]
    t = r.gpu.target(w, h)
    if a[..., 3].min() < 0.9999:
        a = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])
    t.tex.write(np.ascontiguousarray(a, np.float16).tobytes(), alignment=1)
    return t


def download(r: Renderer, t: Target) -> np.ndarray:
    a = r.gpu.read(t, "f4").copy()
    al = a[..., 3:]
    if al.min() < 0.9999:
        np.divide(a[..., :3], np.maximum(al, 1e-5), out=a[..., :3])
        a[..., :3] *= al > 1e-4
        np.clip(al, 0, 1, out=al)
    else:
        al[...] = 1
    return np.nan_to_num(a, copy=False, nan=0.0, posinf=4.0, neginf=0.0)


def _ctx(w: int, h: int, k: float) -> Any:
    from ..core.anim import EvalCtx

    return EvalCtx(t=0.0, dur=1.0, T=0.0, w=w / k, h=h / k)


def _local(r: Renderer, e: Effect) -> bool:
    """True when the effect looks only at the pixel itself, so tiles need no overlap and no position."""
    if e.type == "glsl":
        return False
    s = r.reg.get("effect", e.type)
    if s.id == "lut":
        return True
    m = re.search(r"vec3\s+grade\s*\(\s*vec3\s+\w+\s*,\s*vec2\s+(\w+)\s*\)", s.source)
    if s.fn or s.inputs or s.passes != 1 or not m or re.search(r"\btexture\s*\(\s*tex|\bS[mz]?\(", s.source[: s.source.rfind("vec4 effect(vec2 uv)")]):
        return False
    return not re.search(rf"\b({m.group(1)}|res|gl_FragCoord)\b", s.source[m.end() : s.source.rfind("vec4 effect(vec2 uv)")])


def run_effects(eng: Engine, a: np.ndarray, fxs: list[Effect], k: float) -> np.ndarray:
    h, w = a.shape[:2]

    def whole(r: Renderer, b: np.ndarray, todo: list[Effect], kk: float) -> np.ndarray:
        return download(r, r.effects(upload(r, b), todo, _ctx(b.shape[1], b.shape[0], kk), kk))

    def go(r: Renderer) -> np.ndarray:
        lim = r.gpu.max_size
        if max(w, h) <= lim and w * h <= GPU_PIXELS:
            return whole(r, a, fxs, k)
        cur = a
        for e in fxs:
            if _local(r, e):
                out = np.empty_like(cur)
                for y in range(0, h, 4096):
                    for x in range(0, w, 4096):
                        out[y : y + 4096, x : x + 4096] = whole(r, cur[y : y + 4096, x : x + 4096], [e], k)
                    r.gpu.end_frame()
                cur = out
                continue
            # Effects that depend on the neighbourhood or the position: work on a copy that fits, then give the fine detail back.
            f = min(lim / max(w, h), (GPU_PIXELS / (w * h)) ** 0.5)
            small = cv2.resize(cur, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
            done = whole(r, small, [e], k * f)
            cur = cv2.resize(done, (w, h), interpolation=cv2.INTER_CUBIC) + (cur - cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC))
            np.clip(cur[..., 3], 0, 1, out=cur[..., 3])
        return cur

    return gpu(eng, go)


@dataclass
class Pic:
    eng: Engine
    px: np.ndarray
    path: Path
    exif: Any = None  # PIL Exif of the original
    dpi: tuple[float, float] | None = None
    out: dict[str, Any] = field(default_factory=dict)  # how to write the file: format, quality, max_kb, bits, dpi, strip, matte
    todo: list[Effect] = field(default_factory=list)  # GPU effects not run yet, so a row of them costs one trip
    first: np.ndarray | None = None  # small copy of the original for before/after pictures
    extra: list[tuple[str, np.ndarray, dict[str, Any]]] = field(default_factory=list)  # more files to write: (suffix, pixels, out options)
    group: list[Pic] | None = None  # every picture of a list input, for steps that join them
    memo: dict[Any, Any] = field(default_factory=dict)  # masks and AI answers for the present pixels
    space: str = "srgb"  # primaries of the pixels, see media.icc
    source: str = "sRGB"  # colour space of the original file, in words
    own: str | None = "srgb"  # the same as one of media.icc.SPACES; None = something else
    meta: Any = None  # metadata.Meta of the original
    covered: np.ndarray | None = None  # the picture right after its private places were covered: from then on this is the original, the file is not read again

    @property
    def a(self) -> np.ndarray:
        if self.todo:
            fxs, self.todo = self.todo, []
            self.px = run_effects(self.eng, self.px, fxs, self.k)
        return self.px

    @a.setter
    def a(self, v: np.ndarray) -> None:
        self.todo = []
        self.px = np.asarray(v, np.float32)
        self.memo.clear()

    def tone(self, rgb: np.ndarray) -> None:
        """New colours, same geometry: masks found before stay valid."""
        keep = dict(self.memo)
        self.a = np.dstack([rgb, self.px[..., 3]])
        self.memo.update(keep)

    @property
    def w(self) -> int:
        return self.px.shape[1]

    @property
    def h(self) -> int:
        return self.px.shape[0]

    @property
    def k(self) -> float:
        """Real px per reference px."""
        return min(self.w, self.h) / REF

    def fx(self, type: str, mix: float = 1.0, **params: Any) -> None:
        self.todo.append(Effect(type=type, params=params, mix=mix))

    def ink(self, color: Any) -> np.ndarray:
        """A colour written as sRGB, in the space of this picture."""
        c = np.array(parse_color(color), np.float32)
        return icc.convert(c[None, None], "srgb", self.space)[0, 0]

    def into(self, a: np.ndarray) -> np.ndarray:
        """An sRGB picture in the space of this one."""
        return icc.convert(a, "srgb", self.space)

    def shown(self, a: np.ndarray) -> np.ndarray:
        """Pixels of this picture as sRGB, for looking at."""
        return a if self.space == "srgb" else np.clip(icc.convert(a, self.space, "srgb"), 0, 1)

    def small(self, side: int = 1024) -> np.ndarray:
        """RGB over white, 0..1, shrunk for measuring."""
        a = self.a
        f = side / max(a.shape[:2])
        if f < 1:
            a = cv2.resize(a, (max(1, round(self.w * f)), max(1, round(self.h * f))), interpolation=cv2.INTER_AREA)
        al = a[..., 3:]
        return np.clip(a[..., :3] * al + (1 - al), 0, 1)

    # ---- coordinates: 0..1 fractions of the picture, or its pixels as soon as one value is above 1

    def points(self, pts: Any, what: str = "points") -> np.ndarray:
        try:
            q = np.array([[float(v) for v in p[:2]] for p in pts], np.float64).reshape(-1, 2)
        except (TypeError, ValueError, IndexError):
            raise UserError(f"{what}: expected [x, y] pairs, got {pts!r}") from None
        if len(q) and np.abs(q).max() <= 1.0:
            q = q * [self.w, self.h]
        return q

    def box(self, b: Any, what: str = "box") -> tuple[int, int, int, int]:
        try:
            x0, y0, x1, y1 = (float(v) for v in b)
        except (TypeError, ValueError):
            raise UserError(f"{what}: expected [x0, y0, x1, y1], got {b!r}") from None
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
            x0, x1, y0, y1 = x0 * self.w, x1 * self.w, y0 * self.h, y1 * self.h
        x0, x1, y0, y1 = max(0.0, min(x0, x1)), min(self.w, max(x0, x1)), max(0.0, min(y0, y1)), min(self.h, max(y0, y1))
        r = round(x0), round(y0), round(x1), round(y1)
        if r[2] - r[0] < 1 or r[3] - r[1] < 1:
            raise UserError(f"{what} {b!r} is empty or outside the {self.w}x{self.h} picture", "Use [x0, y0, x1, y1] as fractions 0..1 or as pixels")
        return r


def draw_clip(p: Pic, c: Clip, assets: dict[str, Asset] | None = None) -> None:
    """Draw a project clip (text, shape, image...) on the picture, with everything the compositor can do."""
    if p.space == "srgb":
        p.a = paint_clip(p.eng, p.a, c, p.k, assets)
    else:  # the clip brings sRGB colours; the wide ones of the picture pass through as numbers outside 0..1
        p.a = icc.convert(paint_clip(p.eng, icc.convert(p.a, p.space, "srgb"), c, p.k, assets), "srgb", p.space)


def paint_clip(eng: Engine, a: np.ndarray, c: Clip, k: float, assets: dict[str, Asset] | None = None) -> np.ndarray:
    h, w = a.shape[:2]
    if max(w, h) > 16384:
        raise UserError(f"The picture is {w}x{h}; drawing on it works up to 16384 px a side", "Resize first")
    seq = Sequence(id="s", tracks=[Track(id="t", clips=[c])])
    seq.width, seq.height = w / k, h / k  # type: ignore[assignment]
    c.start, c.duration = 0.0, 10.0

    def go(r: Renderer) -> np.ndarray:
        r.set_doc(Project(id="_photo", name="photo", assets=assets or {}, sequences={"s": seq}, active="s"))
        return download(r, r.clip(seq, seq.tracks[0], c, 0.0, upload(r, a), k))

    return gpu(eng, go)


def blend(eng: Engine, base: np.ndarray, layer: np.ndarray, mode: str = "normal", opacity: float = 1.0) -> np.ndarray:
    """Layer of the same size over base."""
    if mode == "normal":
        return over(base, layer, opacity)
    return gpu(eng, lambda r: download(r, r.blend(upload(r, base), upload(r, layer), mode, opacity)))


def over(base: np.ndarray, layer: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    la = layer[..., 3:] * opacity
    ba = base[..., 3:]
    oa = la + ba * (1 - la)
    rgb = (layer[..., :3] * la + base[..., :3] * ba * (1 - la)) / np.maximum(oa, 1e-6)
    return np.concatenate([rgb, oa], -1).astype(np.float32)


# --------------------------------------------------------------------------- colour


def lin(c: np.ndarray) -> np.ndarray:
    c = np.maximum(c, 0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def srgb(c: np.ndarray) -> np.ndarray:
    c = np.maximum(c, 0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
_M1I, _M2I = np.linalg.inv(_M1).astype(np.float32), np.linalg.inv(_M2).astype(np.float32)


def oklab(rgb: np.ndarray) -> np.ndarray:
    return np.cbrt(lin(rgb) @ _M1.T) @ _M2.T


def unoklab(lab: np.ndarray) -> np.ndarray:
    return srgb((lab @ _M2I.T) ** 3 @ _M1I.T)


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., :3] @ LUMA


def smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo if hi != lo else 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- pixels


def gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur whose cost does not grow with the radius."""
    if sigma < 0.2:
        return a
    f = 1
    while sigma / f > 8 and min(a.shape[:2]) / f > 16:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = a.shape[:2]
    s = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC if f < 8 else cv2.INTER_LINEAR)


def scale_to(a: np.ndarray, w: int, h: int, how: str = "auto") -> np.ndarray:
    """Resize with premultiplied alpha. Shrinking never aliases."""
    if (a.shape[1], a.shape[0]) == (w, h):
        return a
    w, h = max(1, w), max(1, h)
    shrink = w < a.shape[1] or h < a.shape[0]
    mode = {
        "auto": cv2.INTER_AREA if shrink else cv2.INTER_LANCZOS4, "lanczos": cv2.INTER_LANCZOS4, "bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR,
        "nearest": cv2.INTER_NEAREST, "area": cv2.INTER_AREA,
    }[how]  # fmt: skip
    if shrink and how in ("lanczos", "bicubic", "bilinear"):
        return _pil_resize(a, w, h, how)
    has = a.ndim == 3 and a.shape[2] == 4 and a[..., 3].min() < 0.9999
    if has:
        a = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])
    if how == "auto" and shrink and a.ndim == 3:
        out = _pil_resize(a, w, h, "lanczos", pre=True)
    else:
        out = cv2.resize(a, (w, h), interpolation=mode)
    if has:
        al = np.clip(out[..., 3:], 0, 1)
        out = np.concatenate([out[..., :3] / np.maximum(al, 1e-5) * (al > 1e-4), al], -1)
    return np.maximum(out, 0, dtype=np.float32) if how != "nearest" else out


def _pil_resize(a: np.ndarray, w: int, h: int, how: str, pre: bool = False) -> np.ndarray:
    """Pillow's filters widen with the reduction, which OpenCV's do not."""
    from PIL import Image

    f = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR}[how]
    has = not pre and a.ndim == 3 and a.shape[2] == 4 and a[..., 3].min() < 0.9999
    src = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]]) if has else a
    out = np.dstack([np.asarray(Image.fromarray(src[..., i].astype(np.float32)).resize((w, h), f)) for i in range(src.shape[2])])
    if has:
        al = np.clip(out[..., 3:], 0, 1)
        out = np.concatenate([out[..., :3] / np.maximum(al, 1e-5) * (al > 1e-4), al], -1)
    return np.maximum(out, 0).astype(np.float32)


def bgr8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb[..., 2::-1], 0, 1) * 255 + 0.5).astype(np.uint8)


def warp(a: np.ndarray, m: np.ndarray, w: int, h: int, fill: Any = None) -> np.ndarray:
    """Homography source px -> output px. Outside is ``fill`` (RGBA) or transparent; edges are anti-aliased."""
    pre = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]]).astype(np.float32)
    pre = cv2.copyMakeBorder(pre, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    shift = np.array([[1, 0, -1], [0, 1, -1], [0, 0, 1.0]])
    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])  # OpenCV puts pixel centres on whole numbers
    full = np.linalg.inv(half) @ m @ half @ shift
    out = cv2.warpPerspective(pre, full, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    al = np.clip(out[..., 3:], 0, 1)
    if fill is not None:
        f = np.array(fill, np.float32)
        out = np.concatenate([out[..., :3] + f[:3] * f[3] * (1 - al), al + f[3] * (1 - al)], -1)
        al = out[..., 3:]
    if al.min() > 0.997:
        out[..., 3] = 1
        return np.maximum(out, 0)
    return np.concatenate([np.maximum(out[..., :3], 0) / np.maximum(al, 1e-5) * (al > 1e-4), al], -1).astype(np.float32)
