"""Everything a landing page needs from one loop: silent MP4 and WebM (or AV1) under a size limit, for desktop and phone, a still picture and the HTML.

An encoder saves on the last frames of a file, because no later frame is built on them: with x264 they came out 3 to 5 dB worse than the
rest, right beside a fresh first frame. Here those frames get extra bits, and the size is met by one quality for the whole loop, not by a bit rate.
"""

from __future__ import annotations

import html
import math
import os
import re
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Project, Sequence
from ..core.paths import cache_dir, ffmpeg
from .export import export, rate
from .loops import measure

OPTIONS = {"max_kb": 700, "width": None, "phone": None, "phone_width": None, "second": "webm", "alt": "", "url_base": "", "name": None}
TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
Tell = Callable[[float, str], None]


@dataclass
class Part:
    name: str
    seq: Sequence
    w: int
    h: int


def options(given: dict[str, Any]) -> dict[str, Any]:
    bad = [k for k in given if k not in OPTIONS]
    if bad:
        raise UserError(f"The landing export has no option {', '.join(map(repr, bad))}", f"Options: {', '.join(OPTIONS)}")
    o = {**OPTIONS, **{k: v for k, v in given.items() if v is not None}}
    if o["second"] not in ("webm", "av1", "none"):
        raise UserError(f"second={o['second']!r} is not known", 'Use "webm" (VP9), "av1" (smaller, newer browsers) or "none"')
    if not 30 <= float(o["max_kb"]) <= 20000:
        raise UserError(f"max_kb={o['max_kb']} is out of range", "Use 30 to 20000; 700 suits a page")
    return o


def parts(doc: Project, seq: Sequence, o: dict[str, Any]) -> list[Part]:
    """The desktop and the phone version. A sequence made for the phone is used when there is one."""

    def size(s: Sequence, w: int) -> tuple[int, int]:
        w = min(w, s.width) // 4 * 4
        return w, max(2, round(s.height * w / s.width / 2) * 2)

    if seq.end() <= 0:
        raise UserError(f"Sequence {seq.id!r} is empty: nothing to export")
    if seq.end() > 30:
        raise UserError(f"The sequence is {seq.end():.0f}s long", "A loop for a page is 3 to 20 seconds; op make_loop(duration=7) makes one")
    if o["phone"]:
        phone = doc.seq(str(o["phone"]))
    else:
        narrow = [s for s in doc.sequences.values() if s is not seq and s.end() > 0 and s.width / s.height < 0.95 * seq.width / seq.height and s.loops == seq.loops and re.search(r"phone|mobil|vertical|narrow", f"{s.id} {s.name}", re.I)]
        phone = narrow[0] if len(narrow) == 1 else seq
    a = Part("desktop", seq, *size(seq, int(o["width"] or 1280)))
    b = Part("phone", phone, *size(phone, int(o["phone_width"] or 720)))
    return [a] if phone is seq and b.w >= a.w else [a, b]


def _run(args: list[str]) -> None:
    r = subprocess.run([ffmpeg(), "-y", "-v", "error", "-nostdin", *args], capture_output=True, text=True)
    if r.returncode:
        raise UserError(f"ffmpeg failed: {r.stderr.strip()[-600:]}")


CODECS: dict[str, dict[str, Any]] = {
    # crf: the best quality tried, worst: where it stops; half: steps that halve the size
    "mp4": {"ext": "mp4", "crf": 20, "worst": 38, "half": 6, "args": ["-c:v", "libx264", "-preset", "slower", "-profile:v", "high", "-level:v", "4.0", "-pix_fmt", "yuv420p"], "type": "video/mp4"},
    "webm": {"ext": "webm", "crf": 30, "worst": 56, "half": 9, "args": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-deadline", "good", "-cpu-used", "1", "-row-mt", "1", "-g", "9999", "-b:v", "0"], "type": "video/webm"},
    "av1": {"ext": "mp4", "crf": 30, "worst": 58, "half": 9, "args": ["-c:v", "libsvtav1", "-preset", "4", "-pix_fmt", "yuv420p10le", "-g", "9999"], "type": 'video/mp4; codecs="av01.0.08M.10"'},
}  # fmt: skip
LAST = 10  # frames before the seam that get extra bits


def encode(master: Path, out: Path, codec: str, n: int, crf: float, boost: float = 2.0) -> None:
    """boost: how many times the usual bits the last frames may use (H.264; the others keep their quality to the end by themselves)."""
    c = CODECS[codec]
    x = ["-x264-params", "keyint=infinite" + (f":zones={max(0, n - LAST)},{n - 1},b={boost:g}" if boost > 1 else "")] if codec == "mp4" else []
    _run(["-i", str(master), "-map", "0:v:0", "-an", *c["args"], *x, "-crf", f"{crf:g}", *TAGS, "-map_metadata", "-1", *(["-movflags", "+faststart"] if c["ext"] == "mp4" else []), str(out)])


def fit(master: Path, n: int, out: Path, codec: str, limit: int, work: Path) -> dict[str, Any]:
    """The best picture that stays under the limit, and its seam."""
    c = CODECS[codec]
    lo, hi = float(c["crf"]), float(c["worst"])
    q, best = lo, None
    tmp = work / f"{out.stem}-{codec}.{c['ext']}"
    for _ in range(7):
        encode(master, tmp, codec, n, q)
        size = tmp.stat().st_size
        if size <= limit:
            best, hi = q, q
            os.replace(tmp, out)
            if size > 0.9 * limit or q <= c["crf"]:
                break
        else:
            lo = q
        q = min(hi, max(lo, q + c["half"] * math.log2(size / (0.95 * limit))))
        q = round(q if lo + 0.4 < q < hi - 0.4 or (best is None and q >= hi) else (lo + hi) / 2, 1)
        if hi - lo < 0.7 and best is not None:
            break
    if best is None:
        raise UserError(f"{out.name} does not fit into {limit / 1000:.0f} KB ({size / 1000:.0f} KB at the lowest quality tried)", "Raise max_kb, make the loop shorter, or give a smaller width")
    got = measure(out, master)
    if codec == "mp4" and got["last_frames_db"] < got["quality_db"] - 2.5:  # hard to encode there: spend more on it
        encode(master, tmp, codec, n, best + 0.3, 4.0)
        again = measure(tmp, master)
        if tmp.stat().st_size <= limit and again["last_frames_db"] > got["last_frames_db"] + 0.3:
            os.replace(tmp, out)
            got = again
    return {"crf": best, **got}


def deliver(doc: Project, seq: Sequence, folder: Path, given: dict[str, Any], tell: Tell = lambda f, m: None, cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    o = options(given)
    ps = parts(doc, seq, o)
    base = re.sub(r"[^a-z0-9]+", "-", str(o["name"] or doc.id).lower()).strip("-") or "loop"
    limit = int(float(o["max_kb"]) * 1000)
    kinds = ["mp4", *([o["second"]] if o["second"] != "none" else [])]
    folder.mkdir(parents=True, exist_ok=True)
    work = cache_dir("render") / f"landing-{os.getpid()}-{id(o):x}"
    work.mkdir(parents=True)
    files: list[dict[str, Any]] = []
    stills: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    jobs = len(ps) * (1 + len(kinds))
    done = 0
    try:
        for p in ps:
            tell(done / jobs, f"rendering {p.name}")
            master = work / f"{p.name}.mp4"
            r = export(doc, p.seq.id, str(master), "h264", {"crf": 4, "speed": "veryfast", "no_audio": True, "width": p.w}, progress=lambda f, m, d=done: tell((d + 0.9 * f) / jobs, m), cancelled=cancelled)
            del r
            fps = p.seq.fps
            real = measure(master)
            n = real["frames"]
            if real["seam"] != "not visible":
                warnings.append(f"The {p.name} version jumps from its last frame to its first already before encoding: op make_loop on sequence {p.seq.id} first")
            still = folder / f"{base}-{p.name}.webp"
            _still(master, still)
            stills[p.name] = {"path": str(still), "kb": round(still.stat().st_size / 1000), "w": p.w, "h": p.h}
            done += 1
            tell(done / jobs, f"{p.name}: {' and '.join(kinds)}")
            outs = [folder / f"{base}-{p.name}{'-av1' if k == 'av1' else ''}.{CODECS[k]['ext']}" for k in kinds]
            with ThreadPoolExecutor(2) as ex:
                facts = list(ex.map(lambda q, m=master, k=n: fit(m, k, q[1], q[0], limit, work), zip(kinds, outs)))
            for k, out, q in zip(kinds, outs, facts):
                if q["seam"] != "not visible" and real["seam"] == "not visible":
                    warnings.append(f"{out.name}: compression shows at the seam (step {q['jump']}, usual step {q['usual_step']}); a higher max_kb or a smaller width helps")
                files.append({"for": p.name, "path": str(out), "kb": round(out.stat().st_size / 1000), "video": f"{k} {p.w}x{p.h} {rate(fps)} fps", "seconds": round(n / fps, 3), **q})
            done += len(kinds)
            if cancelled():
                raise UserError("Export cancelled")
    finally:
        for f in work.glob("*"):
            f.unlink(missing_ok=True)
        work.rmdir()
    code = snippet(files, stills, str(o["alt"]), str(o["url_base"]))
    page = folder / f"{base}.html"
    page.write_text(code)
    tell(1.0, "done")
    return {"folder": str(folder), "files": files, "stills": stills, "html": str(page), "snippet": code, **({"warnings": warnings} if warnings else {})}


def _still(master: Path, out: Path) -> None:
    """The first frame, so nothing changes on the page when the video starts."""
    from ..media.decode import VideoReader
    from ..media.images import save_image

    rd = VideoReader(str(master))
    try:
        a = rd.frame(0.0).to_ndarray(format="rgb24")
    finally:
        rd.close()
    save_image(np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]).astype(np.float32) / 255, str(out), 84)


def snippet(files: list[dict[str, Any]], stills: dict[str, dict[str, Any]], alt: str, base: str) -> str:
    """Muted, plays inside the page, the still picture first. Who asked for less motion gets the still and downloads no video."""
    url = lambda p: html.escape((base.rstrip("/") + "/" if base else "") + Path(p).name, quote=True)  # noqa: E731
    calm = "(prefers-reduced-motion: no-preference)"
    phone = "(max-width: 767px)"
    src = []
    for name in ("phone", "desktop"):
        for f in sorted((f for f in files if f["for"] == name), key=lambda f: f["path"].endswith("-av1.mp4") - 2 * f["path"].endswith(".webm") - 3 * f["path"].endswith("-av1.mp4")):
            kind = CODECS["av1" if f["path"].endswith("-av1.mp4") else "webm" if f["path"].endswith(".webm") else "mp4"]["type"]
            media = f"{calm} and {phone}" if name == "phone" else calm
            src.append(f"    <source media=\"{media}\" src=\"{url(f['path'])}\" type='{kind}'>")
    d = stills["desktop"]
    small = stills.get("phone")
    pick = f'\n    <source media="{phone}" srcset="{url(small["path"])}" width="{small["w"]}" height="{small["h"]}">' if small else ""
    return f"""<div class="fw-loop" role="img" aria-label="{html.escape(alt, quote=True)}">
  <picture>{pick}
    <img src="{url(d['path'])}" width="{d['w']}" height="{d['h']}" alt="" fetchpriority="high">
  </picture>
  <video autoplay muted loop playsinline preload="auto" disablepictureinpicture aria-hidden="true" tabindex="-1">
{chr(10).join(src)}
  </video>
</div>
<style>
.fw-loop {{ position: relative; overflow: hidden; }}
.fw-loop img {{ display: block; width: 100%; height: auto; }}
.fw-loop video {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
@media (prefers-reduced-motion: reduce) {{ .fw-loop video {{ display: none; }} }}
</style>
"""
