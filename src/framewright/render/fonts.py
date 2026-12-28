"""Font lookup by family, weight and slant, with fallback per character. Shaping and outlines come from HarfBuzz."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import skia
import uharfbuzz as hb

from ..core.errors import UserError
from ..core.paths import REPO, cache_dir, sub

SYSTEM_DIRS = [Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"), Path("~/Library/Fonts").expanduser()]
BUNDLED = REPO / "assets" / "fonts"
WEIGHTS = {"thin": 100, "extralight": 200, "ultralight": 200, "light": 300, "regular": 400, "normal": 400, "book": 400, "medium": 500, "semibold": 600, "demibold": 600, "bold": 700, "extrabold": 800, "ultrabold": 800, "heavy": 800, "black": 900}
FALLBACKS = ["Noto Sans", "Helvetica Neue", "PingFang SC", "Hiragino Sans", "Apple SD Gothic Neo", "Geeza Pro", "Kohinoor Devanagari", "Thonburi", "Arial Hebrew", "Arial Unicode MS", "Apple Symbols"]
EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"
OPTICAL = {"tiktoksans": 14}  # as its single files (ExtraBold, SemiBold ...) are drawn, so that a video looks the same with either
_lock = threading.RLock()


@dataclass(frozen=True)
class FaceInfo:
    path: str
    index: int
    family: str
    weight: int
    italic: bool
    wmin: int = 0
    wmax: int = 0


@dataclass
class Font:
    """One face at one weight, in font units."""

    info: FaceInfo
    hbfont: Any
    upem: int
    ascent: float
    descent: float
    slant: float = 0.0
    embolden: float = 0.0
    color: bool = False
    skia_face: Any = None
    glyphs: dict[int, Any] = field(default_factory=dict)

    def has(self, cp: int) -> bool:
        return bool(self.hbfont.get_nominal_glyph(cp))

    def path(self, gid: int) -> skia.Path:
        p = self.glyphs.get(gid)
        if p is None:
            pen = _Pen()
            self.hbfont.draw_glyph_with_pen(gid, pen)
            p = pen.b.detach()
            if self.slant:
                m = skia.Matrix()
                m.setSkew(-self.slant, 0)
                p = p.makeTransform(m) if hasattr(p, "makeTransform") else _xf(p, m)
            self.glyphs[gid] = p
        return p


def _xf(p: skia.Path, m: skia.Matrix) -> skia.Path:
    out = skia.Path()
    p.transform(m, out)
    return out


class _Pen:
    """fontTools-style pen; flips y so that down is positive."""

    def __init__(self) -> None:
        self.b = skia.PathBuilder()

    def moveTo(self, p: Any) -> None:
        self.b.moveTo(p[0], -p[1])

    def lineTo(self, p: Any) -> None:
        self.b.lineTo(p[0], -p[1])

    def qCurveTo(self, *pts: Any) -> None:
        for i in range(len(pts) - 1):
            c = pts[i]
            e = pts[i + 1] if i == len(pts) - 2 else ((c[0] + pts[i + 1][0]) / 2, (c[1] + pts[i + 1][1]) / 2)
            self.b.quadTo(c[0], -c[1], e[0], -e[1])

    def curveTo(self, a: Any, b: Any, c: Any) -> None:
        self.b.cubicTo(a[0], -a[1], b[0], -b[1], c[0], -c[1])

    def closePath(self) -> None:
        self.b.close()

    def endPath(self) -> None:
        pass


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _scan(path: Path) -> list[dict[str, Any]]:
    from fontTools.ttLib import TTCollection, TTFont

    out = []
    try:
        fonts = TTCollection(str(path), lazy=True).fonts if path.suffix.lower() == ".ttc" else [TTFont(str(path), lazy=True)]
    except Exception:
        return []
    for i, f in enumerate(fonts):
        try:
            n = f["name"]
            fam = n.getDebugName(16) or n.getDebugName(1) or path.stem
            sty = n.getDebugName(17) or n.getDebugName(2) or ""
            os2 = f.get("OS/2")
            w = int(os2.usWeightClass) if os2 else 400
            for k, v in WEIGHTS.items():
                if k in _norm(sty):
                    w = v if k != "bold" or not any(x in _norm(sty) for x in ("semi", "demi", "extra", "ultra")) else w
            it = "italic" in sty.lower() or "oblique" in sty.lower() or bool(os2 and os2.fsSelection & 1)
            d = {"path": str(path), "index": i, "family": fam, "weight": w, "italic": it, "wmin": 0, "wmax": 0}
            if "fvar" in f:
                for a in f["fvar"].axes:
                    if a.axisTag == "wght":
                        d["wmin"], d["wmax"] = int(a.minValue), int(a.maxValue)
            out.append(d)
        except Exception:
            continue
    return out


def user_fonts() -> Path:
    return sub("fonts")


class Registry:
    def __init__(self) -> None:
        self.by_family: dict[str, list[FaceInfo]] = {}
        self.names: dict[str, str] = {}
        self.load()

    def load(self) -> None:
        with _lock:
            cache = cache_dir() / "fonts-index.json"
            try:
                known = json.loads(cache.read_text()) if cache.exists() else {}
            except json.JSONDecodeError:
                known = {}
            fresh: dict[str, Any] = {}
            changed = False
            for d in [BUNDLED, user_fonts(), *SYSTEM_DIRS]:
                if not d.exists():
                    continue
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                        continue
                    key = f"{p}|{int(p.stat().st_mtime)}"
                    if key in known:
                        fresh[key] = known[key]
                    else:
                        fresh[key] = _scan(p)
                        changed = True
            if changed or len(fresh) != len(known):
                cache.write_text(json.dumps(fresh))
            self.by_family.clear()
            for faces in fresh.values():
                for f in faces:
                    self._add(FaceInfo(**f))

    def _add(self, f: FaceInfo) -> None:
        k = _norm(f.family)
        self.names.setdefault(k, f.family)
        lst = self.by_family.setdefault(k, [])
        if f not in lst:
            lst.append(f)

    def add_file(self, path: Path) -> list[str]:
        fams = []
        for f in _scan(path):
            self._add(FaceInfo(**f))
            fams.append(f["family"])
        get_font.cache_clear()
        return fams

    def families(self) -> list[str]:
        return sorted(v for v in self.names.values() if not v.startswith("."))

    def find(self, family: str, weight: int, italic: bool) -> FaceInfo | None:
        faces = self.by_family.get(_norm(family))
        if not faces:
            return None

        def score(f: FaceInfo) -> float:
            w = 0 if f.wmin <= weight <= f.wmax and f.wmax else abs(f.weight - weight) + (0.5 if f.weight < weight else 0)
            return w + (1000 if f.italic != italic else 0)

        return min(faces, key=score)


_registry: Registry | None = None


def registry() -> Registry:
    global _registry
    with _lock:
        if _registry is None:
            _registry = Registry()
        return _registry


@lru_cache(256)
def _face(path: str, index: int) -> Any:
    return hb.Face(hb.Blob.from_file_path(path), index)


def _make(info: FaceInfo, weight: int, italic: bool) -> Font:
    face = _face(info.path, info.index)
    f = hb.Font(face)
    if face.has_var_data:
        axes = {a.tag: a for a in face.axis_infos}
        var: dict[str, float] = {}
        if "wght" in axes:
            var["wght"] = max(axes["wght"].min_value, min(axes["wght"].max_value, weight))
        if "opsz" in axes:
            var["opsz"] = min(axes["opsz"].max_value, OPTICAL.get(_norm(info.family), 32))
        if var:
            f.set_variations(var)
    ex = f.get_font_extents("ltr")
    color = "Color Emoji" in info.family
    return Font(
        info=info, hbfont=f, upem=face.upem, ascent=ex.ascender / face.upem, descent=-ex.descender / face.upem,
        slant=0.21 if italic and not info.italic and not color else 0.0, color=color,
        skia_face=skia.Typeface.MakeFromFile(info.path, info.index) if color else None,
    )  # fmt: skip


@lru_cache(512)
def get_font(family: str, weight: int = 400, italic: bool = False) -> Font:
    p = Path(family).expanduser()
    if p.suffix.lower() in (".ttf", ".otf", ".ttc") and p.exists():
        fams = registry().add_file(p)
        family = fams[0] if fams else family
    info = registry().find(family, weight, italic)
    if info is None:
        got = download_google_font(family)
        info = registry().find(family, weight, italic) if got else None
    if info is None:
        near = [n for n in registry().families() if _norm(family)[:4] in _norm(n)][:8]
        raise UserError(f"No font family {family!r}", f"Similar: {', '.join(near) or 'none'}. catalog(kind='fonts') lists them; all 1,900+ Google Fonts families download on first use.")
    return _make(info, weight, italic)


@lru_cache(1)
def emoji_font() -> Font | None:
    if not Path(EMOJI).exists():
        return None
    return _make(FaceInfo(EMOJI, 0, "Apple Color Emoji", 400, False), 400, False)


@lru_cache(4096)
def fallback_for(cp: int, weight: int) -> Font | None:
    for fam in FALLBACKS:
        info = registry().find(fam, weight, False)
        if info is None:
            continue
        f = get_font(fam, weight, False)
        if f.has(cp):
            return f
    return None


def is_emoji(cp: int) -> bool:
    return (
        0x1F000 <= cp <= 0x1FAFF or cp in (0x200D, 0xFE0F, 0x20E3) or 0x2600 <= cp <= 0x27BF or 0x1F1E6 <= cp <= 0x1F1FF
        or cp in (0x2B50, 0x2B55, 0x2B1B, 0x2B1C, 0x231A, 0x231B, 0x23E9, 0x23F0, 0x23F3, 0x2934, 0x2935, 0x203C, 0x2049, 0x3030, 0x303D)
    )  # fmt: skip


@lru_cache(1)
def google_index() -> dict[str, dict[str, Any]]:
    """Every family in the Google Fonts library: {name: {c: category, p: popularity rank, f: files, s: scripts}}"""
    f = REPO / "assets" / "google-fonts.json"
    return json.loads(f.read_text()) if f.exists() else {}


def download_google_font(family: str) -> bool:
    """Fetch an open-licence family from the Google Fonts repository into the user font folder."""
    from urllib.parse import quote

    import httpx

    want = _norm(family)
    entry = next((v for k, v in google_index().items() if _norm(k) == want), None)
    if entry is None:
        return False
    ok = False
    try:
        with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "framewright"}) as c:
            for p in entry["f"]:
                r = c.get("https://raw.githubusercontent.com/google/fonts/main/" + quote(p))
                if r.status_code == 200:
                    dest = user_fonts() / p.rsplit("/", 1)[-1]
                    dest.write_bytes(r.content)
                    fams = registry().add_file(dest)
                    # some files name themselves slightly differently from the catalogue
                    if fams and _norm(fams[0]) != want:
                        for q in registry().by_family.get(_norm(fams[0]), []):
                            registry().by_family.setdefault(want, []).append(q)
                    ok = True
    except httpx.HTTPError:
        return ok
    return ok
