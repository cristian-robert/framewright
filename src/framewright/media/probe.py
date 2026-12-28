"""What a file is: streams, size, frame rate, colour, rotation."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Asset
from ..core.paths import ffprobe

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".tif", ".tiff", ".bmp", ".jp2", ".jxl", ".tga", ".exr", ".hdr"}
RAW_EXT = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".rw2", ".orf", ".pef", ".srw"}
FONT_EXT = {".ttf", ".otf", ".ttc", ".woff2"}
DATA_EXT = {".srt", ".vtt", ".ass", ".json", ".csv", ".txt", ".lottie"}


def _frac(s: str | None) -> float:
    try:
        return float(Fraction(s or "0"))
    except (ValueError, ZeroDivisionError):
        return 0.0


def ffprobe_json(path: str) -> dict[str, Any]:
    r = subprocess.run(
        [ffprobe(), "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json", path], capture_output=True, text=True, timeout=120
    )
    if r.returncode != 0:
        raise UserError(f"Cannot read media file {path}: {r.stderr.strip()[:300]}")
    return json.loads(r.stdout)


def is_animated_image(p: Path) -> bool:
    if p.suffix.lower() not in {".gif", ".webp", ".png", ".apng", ".avif"}:
        return False
    try:
        from PIL import Image

        with Image.open(p) as im:
            return getattr(im, "n_frames", 1) > 1
    except Exception:
        return False


def probe(path: str | Path) -> Asset:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise UserError(f"File not found: {p}")
    st = p.stat()
    ext = p.suffix.lower()
    common: dict[str, Any] = {"path": str(p), "name": p.name, "size_bytes": st.st_size, "mtime": st.st_mtime}
    if ext == ".cube" or ext == ".3dl":
        return Asset(kind="lut", **common)
    if ext in FONT_EXT:
        return Asset(kind="font", **common)
    if ext in (".json", ".lottie", ".tgs"):
        from ..render import lottie

        if lottie.is_lottie(p):
            return Asset(kind="lottie", has_alpha=True, **lottie.facts(str(p)), **common)
    if ext in DATA_EXT:
        return Asset(kind="data", **common)
    if ext == ".svg":
        from ..render.shapes import svg_size

        w, h = svg_size(p)
        return Asset(kind="svg", width=w, height=h, has_alpha=True, **common)
    if ext in {".psd", ".psb"}:
        from .images import load_image

        im = load_image(str(p))
        return Asset(kind="image", width=im.shape[1], height=im.shape[0], has_alpha=bool(im[..., 3].min() < 1), **common)
    if (ext in IMAGE_EXT or ext in RAW_EXT or ext == ".gif") and not is_animated_image(p):
        from .images import image_info

        w, h, alpha, info = image_info(p)
        return Asset(kind="image", width=w, height=h, has_alpha=alpha, info=info, **common)
    d = ffprobe_json(str(p))
    v = next((s for s in d["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    audios = [s for s in d["streams"] if s["codec_type"] == "audio"]
    dur = float(d["format"].get("duration") or 0)
    if v is None:
        if not audios:
            raise UserError(f"{p.name} has no video, audio or image content")
        a = audios[0]
        return Asset(
            kind="audio", duration=dur, has_audio=True,
            info={"codec": a["codec_name"], "sample_rate": int(a.get("sample_rate", 0)), "channels": a.get("channels", 0), "tags": d["format"].get("tags", {})},
            **common,
        )  # fmt: skip
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"]))) % 360
    w, h = int(v["width"]), int(v["height"])
    sar = _frac(v.get("sample_aspect_ratio", "1:1").replace(":", "/")) or 1.0
    if sar != 1.0:
        w = int(round(w * sar))
    if rot in (90, 270):
        w, h = h, w
    fps = _frac(v.get("avg_frame_rate")) or _frac(v.get("r_frame_rate")) or 30.0
    vdur = float(v.get("duration") or dur or 0)
    pix = v.get("pix_fmt", "")
    alpha = any(k in pix for k in ("yuva", "rgba", "argb", "bgra", "abgr", "gbrap", "ya8", "ya16", "pal8")) or v.get("tags", {}).get("alpha_mode") == "1"
    trc = v.get("color_transfer", "")
    space = {"smpte2084": "pq", "arib-std-b67": "hlg"}.get(trc, "auto")
    info: dict[str, Any] = {
        "codec": v["codec_name"], "pix_fmt": pix, "bitrate": int(d["format"].get("bit_rate") or 0),
        "color": {k: v.get(k) for k in ("color_space", "color_transfer", "color_primaries", "color_range") if v.get(k)},
        "audio": [{"codec": a["codec_name"], "channels": a.get("channels"), "sample_rate": int(a.get("sample_rate", 0)), "lang": a.get("tags", {}).get("language")} for a in audios],
        "vfr": abs(_frac(v.get("avg_frame_rate")) - _frac(v.get("r_frame_rate"))) > 0.5,
    }  # fmt: skip
    if sar != 1.0:
        info["sar"] = sar
    if d.get("chapters"):
        info["chapters"] = [{"t": float(c["start_time"]), "name": c.get("tags", {}).get("title", "")} for c in d["chapters"]]
    created = d["format"].get("tags", {}).get("creation_time")
    if created:
        info["created"] = created
    return Asset(
        kind="video", duration=vdur or dur, width=w, height=h, fps=round(fps, 4), has_audio=bool(audios), has_alpha=alpha, rotation=rot,
        color={"space": space} if space != "auto" else {}, info=info, **common,
    )  # fmt: skip
