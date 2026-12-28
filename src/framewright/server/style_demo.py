"""The steps of a video style, run on a small made-up film: the picture in the catalogue, and the proof that the steps work as written."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core import transcript as tx
from ..core.model import VIDEO_FONT, Asset, Project, Sequence, Track, new_id
from ..core.paths import cache_dir, ffmpeg
from ..library.video_styles import STYLES, Style
from ..media.images import load_image
from ..media.probe import probe
from ..ops.registry import Ed, run_op

PICTURES = Path(__file__).resolve().parents[3] / "assets/preview"
PART = (355, 14, 216, 384)  # the man in photo.jpg
FPS = 24


def words(speech: str) -> list[dict[str, Any]]:
    """The example speech with a time for every word, as a brisk speaker would say it."""
    out, t = [], 0.12
    for w in speech.split():
        d = 0.13 + 0.035 * len(w.strip(".,?!:"))
        out.append({"t0": round(t, 3), "t1": round(t + d, 3), "text": w})
        t += d + (0.3 if w[-1] in ".?!" else 0.14 if w[-1] in ",:" else 0.05)
    return out


def _film(f: Path, frames: Any, seconds: float, voice: bool) -> Path:
    if f.exists():
        return f
    first = frames(0)
    h, w = first.shape[:2]
    tmp = f.with_suffix(".tmp.mp4")
    sound = ["-f", "lavfi", "-i", f"sine=frequency=180:duration={seconds}"] if voice else []
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", *sound, "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", *(["-af", "volume=-22dB", "-c:a", "aac", "-shortest"] if voice else []), str(tmp)], stdin=subprocess.PIPE)
    assert p.stdin
    for i in range(round(seconds * FPS)):
        p.stdin.write(np.ascontiguousarray(frames(i)).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("the example film could not be written")
    tmp.replace(f)
    return f


def material(s: Style) -> tuple[dict[str, Asset], list[dict[str, Any]], dict[str, Any]]:
    """Files for the placeholders of a style, the words of its speech, and the face in the speaker's film."""
    from ..stills.demo import app_screen

    d = cache_dir("style-demo")
    said = words(s.speech)
    long = said[-1]["t1"] + 1.2
    x, y, w, h = PART
    photo = (load_image(str(PICTURES / "photo.jpg"))[..., :3] * 255).astype(np.uint8)
    man = cv2.resize(photo[y : y + h, x : x + w], (540, 960), interpolation=cv2.INTER_CUBIC)
    matte = cv2.resize((load_image(str(PICTURES / "speaker-matte.png"))[..., :3] * 255).astype(np.uint8), (540, 960), interpolation=cv2.INTER_CUBIC)
    sway = lambda a, i: cv2.warpAffine(a, np.float32([[1, 0, 5 * np.sin(i / 19)], [0, 1, 3 * np.sin(i / 13)]]), (540, 960), borderMode=cv2.BORDER_REPLICATE)  # type: ignore[arg-type]
    wide = cv2.resize(photo[60:534, 120:900], (1280, 778), interpolation=cv2.INTER_CUBIC)[29:749]
    other = cv2.resize((load_image(str(PICTURES / "photo2.jpg"))[..., :3] * 255).astype(np.uint8)[:, 330:1280], (1282, 720), interpolation=cv2.INTER_CUBIC)[:, :1280]
    screen = np.hstack([cv2.resize(app_screen(i)[60:2300, :, :3], (426, 791))[:720] for i in range(3)])
    screen = np.hstack([screen, np.full((720, 2, 3), 246, np.uint8)])
    pan = lambda a, k: lambda i: cv2.warpAffine(a, np.float32([[1.06, 0, -38 + k * i], [0, 1.06, -20 + 0.3 * i]]), (1280, 720), borderMode=cv2.BORDER_REPLICATE)  # type: ignore[arg-type]
    made = {"<speaker>": _film(d / f"speaker-{long:.2f}.mp4", lambda i: sway(man, i), long, True), "matte": _film(d / f"matte-{long:.2f}.mp4", lambda i: sway(matte, i), long, False)}
    made["<clip 1>"] = _film(d / ("screen.mp4" if s.id == "glass" else "wide.mp4"), pan(screen if s.id == "glass" else wide, 0.3), 5.0, False)
    made["<clip 2>"] = _film(d / "other.mp4", pan(other, -0.3), 5.0, False)
    if s.id == "glass":
        made["<voice>"] = made["<speaker>"]
    assets = {k: probe(f) for k, f in made.items()}
    assets["matte"].tags = ["matte", "remove_background"]
    assets["matte"].derived_from = assets["<speaker>"].id
    face = {"name": "face1", "kind": "face", "ref_t": 0.0, "t": [0.0, long], "x": [0.513, 0.513], "y": [0.252, 0.252], "w": [0.28, 0.28], "h": [0.158, 0.158], "scale": [1.0, 1.0], "rotation": [0.0, 0.0], "asset": assets["<speaker>"].id}
    return assets, said, face


def fill(o: Any, assets: dict[str, Asset]) -> Any:
    if isinstance(o, dict):
        return {k: fill(v, assets) for k, v in o.items()}
    if isinstance(o, list):
        return [fill(v, assets) for v in o]
    return assets[o].id if isinstance(o, str) and o in assets else o


def play(engine: Any, sid: str) -> tuple[Project, list[str]]:
    """The example film of a style, made with its own steps. Returns the document and everything the steps warned about."""
    s = STYLES[sid]
    assets, said, face = material(s)
    tall = s.shape.startswith("9:16")
    seq = Sequence(id="main", width=1080 if tall else 1920, height=1920 if tall else 1080, fps=FPS, tracks=[Track(id="v1", name="Main"), Track(id="v2", name="Overlay"), Track(id="a1", type="audio", name="Music", bus="music")])
    doc = Project(id=new_id("_demo"), name=s.name, font=VIDEO_FONT, active="main", sequences={"main": seq}, assets={a.id: a for a in assets.values()}, tracks_data={"mt_face": face})
    notes: list[str] = []
    try:
        tx.save(doc, (assets.get("<voice>") or assets["<speaker>"]).id, {"lang": "en", "words": said, "text": s.speech})
        for step in s.steps:
            for o in step.ops:
                ed = Ed(doc, seq, grab=engine.frames)
                run_op(ed, fill(json.loads(json.dumps(o)), assets))
                notes += [f"{step.title}: {w}" for w in ed.warnings]
    except BaseException:
        forget(doc)
        raise
    return doc, notes


def forget(doc: Project) -> None:
    shutil.rmtree(tx.folder(doc).parent, ignore_errors=True)


def pictures(engine: Any, sid: str) -> tuple[list[np.ndarray], list[str]]:
    """Four moments of the example film."""
    from ..core.spoken import seq_time

    doc, _ = play(engine, sid)
    try:
        seq = doc.seq()
        ts = [seq_time(doc, seq, t) for t in STYLES[sid].stills]
        return engine.frames(doc, seq.id, ts, 360 if seq.height > seq.width else 720), [f"{t:.1f} s" for t in ts]
    finally:
        forget(doc)
