"""Signal-level analysis that needs no models."""

from __future__ import annotations

import re
import subprocess
from typing import Any

import numpy as np

from ..audio.engine import measure
from ..audio.source import SR, as_float, load
from ..core.errors import UserError
from ..core.model import Asset
from ..core.paths import ffmpeg
from .registry import Job, P, Result, tool


@tool("scene_detect", "video", "Find the cuts in an edited video", {"threshold": P(0.28, 0.05, 1, "Lower finds more cuts"), "min_length": P(0.4, 0, 10, "Shortest shot between two cuts, in seconds; jumps that return within this time count as flashes. A shorter first or last shot is still found")}, returns="cuts and shots with start/end", bare="returns times")
def scene_detect(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from ._vision_util import CUTS_V, scan_cuts

    cuts = [round(c, 3) for c in scan_cuts(asset, 0.0, None, float(p["threshold"]), float(p["min_length"]), lambda t: job.progress(t / max(0.1, asset.duration), "scanning for cuts"))]
    edges = [0.0, *cuts, asset.duration]
    shots = [{"start": round(a, 3), "end": round(b, 3)} for a, b in zip(edges, edges[1:]) if b - a > 0.5 / (asset.fps or 30)]
    return Result(data={"cuts": cuts, "shots": len(shots)}, sidecar={"v": CUTS_V, "cuts": cuts, "shots": shots}, use="Split the clip at these times, or add clips with src_in/duration per shot.")


def speech_level(mono: np.ndarray, hop: int) -> np.ndarray:
    m = len(mono) // hop
    return 20 * np.log10(np.sqrt((mono[: m * hop].reshape(m, hop) ** 2).mean(1)) + 1e-7)


@tool("silence_detect", "video,audio", "Find silent stretches", {"threshold_db": P(None, desc="Level in dBFS; empty = 18 dB under the typical speech level"), "min_length": P(0.35, 0.05, 10, "Shortest silence in seconds"), "padding": P(0.08, 0, 1, "Kept at each side")}, returns="silences and the parts with sound")
def silence_detect(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    x = load(asset)
    if len(x) == 0:
        raise UserError(f"{asset.name} has no audio")
    hop = SR // 100
    lv = np.concatenate([speech_level(as_float(x[i : i + SR * 600]).mean(1), hop) for i in range(0, len(x), SR * 600)])
    loud = float(np.percentile(lv, 90))
    floor = float(np.percentile(lv, 8))
    thr = float(p["threshold_db"]) if p["threshold_db"] is not None else max(min(loud - 18, floor + (loud - floor) * 0.35), -70)
    quiet = np.convolve(lv, np.ones(3) / 3, "same") < thr
    out: list[list[float]] = []
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            a, b = i / 100 + p["padding"] * (i > 0), j / 100 - p["padding"] * (j < len(quiet))
            if (j - i) / 100 >= p["min_length"] and b - a > 0.02:
                out.append([round(a, 3), round(b, 3)])
            i = j
        else:
            i += 1
    total = sum(b - a for a, b in out)
    return Result(data={"silences": out if len(out) <= 60 else out[:60], "count": len(out), "total_seconds": round(total, 2), "threshold_db": round(thr, 1)}, sidecar={"silences": out, "threshold_db": thr}, use="edit op remove_silence cuts these from the timeline in one step.")


@tool("loudness", "video,audio", "Measure loudness, peaks and range", returns="LUFS, true peak, RMS, range")
def loudness(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    m = measure(as_float(load(asset)[: SR * 3600]))
    return Result(data=m, sidecar=m)


@tool("quality_check", "video", "Find black, frozen, blurry, over- or under-exposed stretches", returns="problem ranges and overall picture statistics", bare="returns times and averages of the whole picture")
def quality_check(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    r = subprocess.run(
        [ffmpeg(), "-nostdin", "-hide_banner", "-i", asset.path, "-an", "-vf", "scale=480:-2,blackdetect=d=0.2:pix_th=0.08,freezedetect=n=0.002:d=0.7,fps=4,blurdetect=block_width=32:block_height=32,signalstats,metadata=print:file=-", "-f", "null", "-"],
        capture_output=True, text=True,
    )  # fmt: skip
    ranges = lambda pat: [[round(float(a), 2), round(float(b), 2)] for a, b in re.findall(pat, r.stderr)]  # noqa: E731
    black = ranges(r"black_start:([\d.]+) black_end:([\d.]+)")
    fs = [float(v) for v in re.findall(r"freeze_start: ([\d.]+)", r.stderr)]
    fe = [float(v) for v in re.findall(r"freeze_end: ([\d.]+)", r.stderr)]
    freeze = [[round(a, 2), round(b, 2)] for a, b in zip(fs, fe + [asset.duration] * (len(fs) - len(fe)))]

    def series(key: str) -> np.ndarray:
        return np.array([float(v) for v in re.findall(rf"{re.escape(key)}=([\d.]+)", r.stdout)])

    y, sat, blur = series("signalstats.YAVG"), series("signalstats.SATAVG"), series("lavfi.blur")

    def spans(mask: np.ndarray) -> list[list[float]]:
        out = []
        i = 0
        while i < len(mask):
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= 2:
                out.append([round(i / 4, 2), round(j / 4, 2)])
            i = max(j, i + 1)
        return out

    med = float(np.median(blur)) if len(blur) else 0
    d = {
        "black": black, "frozen": freeze,
        "blurry": spans(blur > max(med * 1.6, med + 3)) if len(blur) else [], "dark": spans(y < 32) if len(y) else [], "bright": spans(y > 215) if len(y) else [],
        "mean_brightness": round(float(y.mean()) / 255, 3) if len(y) else None, "mean_saturation": round(float(sat.mean()) / 255, 3) if len(sat) else None,
    }  # fmt: skip
    return Result(data=d, sidecar=d)
