"""File jobs without a project: trim, join, convert, extract, resize. Facts come from the finished file."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, Sequence, Track
from ..core.paths import ffmpeg, ffprobe
from ..core.timecode import fmt, parse_time
from ..media.probe import probe

if TYPE_CHECKING:
    from .engine import Engine, JobState
    from .tools import Out

OPTIONS: dict[str, dict[str, Any]] = {
    "info": {}, "trim": {"start": 0, "end": None, "duration": None, "exact": True, "crf": 16}, "concat": {"width": None, "height": None, "fps": None, "fit": "contain", "exact": False, "crf": 17},
    "convert": {"preset": "h264"}, "extract_audio": {"format": None, "stream": 0, "start": None, "end": None}, "replace_audio": {"audio": None, "keep_original_db": None, "offset": 0.0, "loop": False, "gain_db": 0.0, "fade_out": 0.0},
    "gif": {"start": 0, "end": None, "width": 480, "fps": 15, "colors": 256, "loop": 0, "speed": 1.0, "max_mb": None}, "frame": {"time": 0, "width": None, "quality": 95}, "speed": {"factor": None, "keep_pitch": True, "smooth": False, "crf": 17},
    "resize": {"width": None, "height": None, "fit": "contain", "background": "#000000", "crf": 17}, "rotate": {"degrees": 90, "exact": False, "flip": None, "crf": 17}, "contact_sheet": {"count": 12, "columns": None, "width": 1600, "times": True}, "loop_check": {},
}  # fmt: skip
VIDEO_OUT = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_OUT = {"mp3": ["-c:a", "libmp3lame", "-b:a", "320k"], "wav": ["-c:a", "pcm_s24le"], "m4a": ["-c:a", "aac", "-b:a", "256k"], "flac": ["-c:a", "flac"], "ogg": ["-c:a", "libvorbis", "-q:a", "7"], "opus": ["-c:a", "libopus", "-b:a", "160k"], "aac": ["-c:a", "aac", "-b:a", "256k"]}


def run(eng: Engine, action: str, input: str | list[str], output: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any] | Out:
    if action not in OPTIONS:
        raise UserError(f"Unknown quick action {action!r}", f"Actions: {', '.join(OPTIONS)}")
    given = options or {}
    known = OPTIONS[action]
    extra = _preset_options() if action == "convert" else set()
    bad = [k for k in given if k not in known and k not in extra]
    if bad:
        raise UserError(f"{action} has no option {', '.join(map(repr, bad))}", f"Options: {', '.join([*known, *sorted(extra)]) or 'none'}")
    o = {**known, **given}
    files = [Path(p).expanduser() for p in ([input] if isinstance(input, str) else input)]
    if not files:
        raise UserError(f"{action} needs an input file")
    if len(files) > 1 and action not in ("concat", "info"):
        raise UserError(f"{action} takes one file, got {len(files)}", "Use concat to join files, or call it once per file")
    fn = globals()[f"_{action}"]
    if action == "info":
        return fn(eng, files, output, o)
    assets = [probe(f) for f in files]

    def go(j: JobState) -> Any:
        return fn(eng, assets if action == "concat" else assets[0], output, o, lambda f, m: eng.update(j, f, m), j.cancel.is_set)

    from .tools import Out as OutT

    d = eng.wait(eng.submit("quick", f"{action} {files[0].name}", go, heavy=action in ("convert",)), 280)
    pics = d.pop("_pics", []) if isinstance(d, dict) else []
    return OutT(d, pics) if pics else d


# --------------------------------------------------------------------------- helpers


def _dest(a: Asset, output: str | None, suffix: str, ext: str, allowed: set[str] | None = None) -> Path:
    src = Path(a.path)
    if output is None:
        d = src.with_name(f"{src.stem}-{suffix}{ext}")
        n = 2
        while d.exists():
            d = src.with_name(f"{src.stem}-{suffix}-{n}{ext}")
            n += 1
        return d
    d = Path(output).expanduser()
    if d.is_dir() or output.endswith("/"):
        d = d / f"{src.stem}-{suffix}{ext}"
    if not d.suffix:
        d = d.with_suffix(ext)
    if allowed and d.suffix.lower() not in allowed:
        raise UserError(f"Cannot write {d.suffix} here", f"Use {', '.join(sorted(allowed))}")
    if d.exists() and d.resolve() == src.resolve():
        raise UserError("The output is the input file, which is never overwritten", "Choose another name, or leave output out")
    d.parent.mkdir(parents=True, exist_ok=True)
    return d


def _ff(args: list[str], dest: Path, dur: float = 0.0, progress: Callable[[float, str], None] | None = None, cancelled: Callable[[], bool] = lambda: False) -> None:
    """Run ffmpeg into a temporary name beside the target, so a failure never leaves half a file."""
    tmp = dest.with_name(f".{dest.stem}.part{dest.suffix}")
    cmd = [ffmpeg(), "-y", "-nostdin", "-v", "error", "-progress", "pipe:1", "-nostats", *args, str(tmp)]
    with tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
        assert p.stdout
        for line in p.stdout:
            if cancelled():
                p.kill()
                break
            if progress and dur and line.startswith("out_time_us=") and line[12:].strip().isdigit():
                progress(min(0.99, int(line[12:]) / 1e6 / dur), "encoding")
        code = p.wait()
        err.seek(0)
        msg = err.read().strip()
    if cancelled() or code:
        tmp.unlink(missing_ok=True)
        if cancelled():
            raise UserError("Cancelled")
        raise UserError(f"ffmpeg failed: {msg[-600:]}")
    tmp.replace(dest)


def _facts(dest: Path, **extra: Any) -> dict[str, Any]:
    a = probe(dest)
    d: dict[str, Any] = {"path": str(dest), "size_mb": round(dest.stat().st_size / 1e6, 3)}
    if a.kind == "video":
        d |= {"duration": round(a.duration, 3), "size": f"{a.width}x{a.height}", "fps": round(a.fps, 3), "codec": a.info.get("codec"), "audio": _audio(a)}
    elif a.kind == "audio":
        d |= {"duration": round(a.duration, 3), "codec": a.info.get("codec"), "sample_rate": a.info.get("sample_rate"), "channels": a.info.get("channels")}
    elif a.kind == "image":
        d |= {"size": f"{a.width}x{a.height}"}
    return d | {k: v for k, v in extra.items() if v is not None}


def _audio(a: Asset) -> str:
    s = (a.info.get("audio") or [None])[0]
    return f"{s['codec']} {s['sample_rate']} Hz {s['channels']}ch" if s else "none"


def _need(a: Asset, *kinds: str) -> None:
    if a.kind not in kinds:
        raise UserError(f"{a.name} is {'an ' if a.kind[0] in 'aeiou' else 'a '}{a.kind} file, and this needs {' or '.join(kinds)}", "Use the photo tool for pictures" if a.kind == "image" else None)


def _encode(a: Asset | None, ext: str, crf: Any, audio: bool = True) -> list[str]:
    """Visually lossless picture and good sound for the container."""
    if ext == ".webm":
        return ["-c:v", "libvpx-vp9", "-crf", str(int(crf) + 8), "-b:v", "0", "-row-mt", "1", "-cpu-used", "3", "-pix_fmt", "yuv420p", *(["-c:a", "libopus", "-b:a", "160k"] if audio else ["-an"])]
    color = (a.info.get("color") if a else None) or {}
    deep = bool(a and "10" in str(a.info.get("pix_fmt", "")) and a.color.get("space") in ("pq", "hlg"))
    tags = [q for k, f in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"), ("color_space", "-colorspace")) if color.get(k) for q in (f, color[k])]
    v = ["-c:v", "libx265", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-x265-params", "log-level=error"] if deep else ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p"]
    return [*v, *tags, *(["-c:a", "aac", "-b:a", "256k"] if audio else ["-an"]), *(["-movflags", "+faststart"] if ext in (".mp4", ".mov", ".m4v") else [])]


def _container(a: Asset) -> str:
    e = Path(a.path).suffix.lower()
    return e if e in VIDEO_OUT else ".mp4"


def _even(v: float) -> int:
    return max(2, round(v / 2) * 2)


def _span(a: Asset, start: Any, end: Any, duration: Any = None) -> tuple[float, float]:
    fps = a.fps or 30
    s = parse_time(start if start is not None else 0, fps, a.duration)
    e = s + float(duration) if duration is not None else a.duration if end is None else parse_time(end, fps, a.duration)
    e = min(e, a.duration) if a.duration else e
    if not 0 <= s < e:
        raise UserError(f"Nothing between {s:.2f}s and {e:.2f}s", f"{a.name} is {a.duration:.2f}s long")
    return s, e


# --------------------------------------------------------------------------- actions


def _info(eng: Engine, files: list[Path], output: str | None, o: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for f in files:
        a = probe(f)
        d: dict[str, Any] = {"path": a.path, "kind": a.kind, "size_mb": round(a.size_bytes / 1e6, 2)}
        if a.kind == "video":
            br = a.info.get("bitrate") or 0
            c = a.info.get("color") or {}
            d |= {
                "duration": f"{fmt(a.duration)} ({a.duration:.3f}s)", "size": f"{a.width}x{a.height}", "aspect": _aspect(a.width, a.height), "fps": round(a.fps, 3), "video": f"{a.info.get('codec')} {a.info.get('pix_fmt')}", "mbps": round(br / 1e6, 2),
                "audio": [f"{s['codec']} {s['sample_rate']} Hz {s['channels']}ch" + (f" ({s['lang']})" if s.get("lang") and s["lang"] != "und" else "") for s in a.info.get("audio", [])] or "none",
            }  # fmt: skip
            if a.color.get("space"):
                d["hdr"] = a.color["space"]
            elif c:
                d["color"] = "/".join(str(v) for v in c.values())
            for k, v in (("rotation", a.rotation), ("alpha", a.has_alpha), ("variable_frame_rate", a.info.get("vfr")), ("chapters", len(a.info.get("chapters", []))), ("created", a.info.get("created"))):
                if v:
                    d[k] = v
            keys = _keyframes(a, 0, min(a.duration, 60))
            if len(keys) > 1:
                d["keyframe_every"] = f"{np.mean(np.diff(keys)):.2f}s"
        elif a.kind == "audio":
            d |= {"duration": f"{fmt(a.duration)} ({a.duration:.3f}s)", "codec": a.info.get("codec"), "sample_rate": a.info.get("sample_rate"), "channels": a.info.get("channels"), "tags": a.info.get("tags") or None}
        elif a.kind == "image":
            d |= {"size": f"{a.width}x{a.height}", "aspect": _aspect(a.width, a.height), "megapixels": round(a.width * a.height / 1e6, 1), "alpha": a.has_alpha, **a.info}
        rows.append({k: v for k, v in d.items() if v is not None})
    return rows[0] if len(rows) == 1 else {"files": rows, "total_seconds": round(sum(probe(f).duration for f in files), 2)}


def _aspect(w: int, h: int) -> str:
    for n, r in (("16:9", 16 / 9), ("9:16", 9 / 16), ("1:1", 1.0), ("4:5", 0.8), ("5:4", 1.25), ("4:3", 4 / 3), ("3:4", 0.75), ("3:2", 1.5), ("2:3", 2 / 3), ("21:9", 64 / 27), ("2.39:1", 2.39), ("1.85:1", 1.85)):
        if h and abs(w / h / r - 1) < 0.01:
            return n
    return f"{w / max(1, h):.2f}:1"


def _keyframes(a: Asset, t0: float, t1: float) -> list[float]:
    r = subprocess.run(
        [ffprobe(), "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries", "frame=pts_time", "-of", "csv=p=0", "-read_intervals", f"{max(0, t0):.3f}%{t1:.3f}", a.path], capture_output=True, text=True, timeout=120
    )
    return sorted(float(x.strip(", ")) for x in r.stdout.split() if x.strip(", ") and x.strip(", ") != "N/A")


def _trim(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video", "audio")
    s, e = _span(a, o["start"], o["end"], o["duration"])
    if a.kind == "audio":
        ext = Path(a.path).suffix.lower()
        dest = _dest(a, output, "trim", ext if ext[1:] in AUDIO_OUT else ".wav")
        _ff(["-ss", f"{s:.6f}", "-i", a.path, "-t", f"{e - s:.6f}", "-map", "0:a:0", *AUDIO_OUT.get(dest.suffix[1:].lower(), [])], dest, e - s, progress, cancelled)
        return _facts(dest, cut=f"{s:.3f}s to {e:.3f}s, exact")
    dest = _dest(a, output, "trim", _container(a), VIDEO_OUT)
    if o["exact"]:
        args = ["-ss", f"{s:.6f}", "-i", a.path, "-t", f"{e - s:.6f}", "-map", "0:v:0", "-map", "0:a?", *_encode(a, dest.suffix.lower(), o["crf"])]
        _ff(args, dest, e - s, progress, cancelled)
        return _facts(dest, cut=f"{s:.3f}s to {e:.3f}s, exact to the frame, re-encoded at near-lossless quality", hint="exact: false copies without quality loss and is instant, but starts at a keyframe")
    keys = _keyframes(a, max(0, s - 30), s + 0.001)
    k = max((x for x in keys if x <= s + 1e-3), default=0.0)
    # With B-frames ffmpeg seeks an eighth of a second early, which would land on the keyframe before.
    at = k + (0.135 if _reorders(a) else 0.0005) if k else 0.0
    _ff(["-ss", f"{at:.6f}", "-i", a.path, "-t", f"{e - at:.6f}", "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-avoid_negative_ts", "make_zero", *(["-movflags", "+faststart"] if dest.suffix.lower() in (".mp4", ".mov") else [])], dest, e - s, progress, cancelled)
    r = _facts(dest)
    extra = r["duration"] - (e - k)
    if abs(extra) > 0.2:  # say what the file shows, not what was asked for
        k = max(0.0, k - extra)
    early = s - k
    r["cut"] = f"copied without re-encoding from the keyframe at {k:.3f}s" + (f", {early:.2f}s before the requested start" if early > 0.02 else "") + f", to {e:.3f}s"
    return r


def _reorders(a: Asset) -> bool:
    r = subprocess.run([ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=has_b_frames", "-of", "csv=p=0", a.path], capture_output=True, text=True, timeout=60)
    return r.stdout.strip().strip(",") not in ("", "0", "N/A")


def _signature(a: Asset) -> tuple[Any, ...]:
    d = json.loads(subprocess.run([ffprobe(), "-v", "error", "-show_entries", "stream=codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,time_base,sample_rate,channels,sample_aspect_ratio,color_transfer", "-of", "json", a.path], capture_output=True, text=True, timeout=120).stdout or "{}")
    return tuple(json.dumps(s, sort_keys=True) for s in d.get("streams", []) if s.get("codec_type") in ("video", "audio"))


def _concat(eng: Engine, assets: list[Asset], output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    if len(assets) < 2:
        raise UserError("concat needs at least two files", 'Pass them in order: input=["a.mp4", "b.mp4"]')
    if all(a.kind == "audio" for a in assets):
        dest = _dest(assets[0], output, "joined", ".wav" if Path(assets[0].path).suffix.lower()[1:] not in AUDIO_OUT else Path(assets[0].path).suffix.lower())
        n = len(assets)
        g = "".join(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}];" for i in range(n)) + "".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[a]"
        _ff([*(x for a in assets for x in ("-i", a.path)), "-filter_complex", g, "-map", "[a]", *AUDIO_OUT.get(dest.suffix[1:].lower(), [])], dest, sum(a.duration for a in assets), progress, cancelled)
        return _facts(dest, joined=n)
    for a in assets:
        _need(a, "video", "image")
    total = sum(a.duration or 3.0 for a in assets)
    same = len({_signature(a) for a in assets}) == 1 and assets[0].kind == "video" and not any(o[k] for k in ("width", "height", "fps", "exact"))
    dest = _dest(assets[0], output, "joined", _container(assets[0]), VIDEO_OUT)
    if same and dest.suffix.lower() == Path(assets[0].path).suffix.lower():
        with tempfile.TemporaryDirectory() as t:
            lst = Path(t) / "list.txt"
            lst.write_text("".join("file '{}'\n".format(a.path.replace("'", "'\\''")) for a in assets))
            _ff(["-f", "concat", "-safe", "0", "-i", str(lst), "-map", "0:v:0", "-map", "0:a?", "-c", "copy", *(["-movflags", "+faststart"] if dest.suffix.lower() in (".mp4", ".mov") else [])], dest, total, progress, cancelled)
        r = _facts(dest, joined=len(assets), how="copied without re-encoding, all files have the same format")
        if abs(r["duration"] - total) < 0.25:
            return r
        # some files do not join cleanly by copying: fall through and encode
    big = max((a for a in assets if a.kind == "video"), key=lambda a: a.width * a.height, default=assets[0])
    W, H = _even(o["width"] or (o["height"] * big.width / big.height if o["height"] else big.width)), _even(o["height"] or (o["width"] * big.height / big.width if o["width"] else big.height))
    fps = float(o["fps"] or max((a.fps for a in assets if a.kind == "video"), default=30))
    sound = any(a.has_audio for a in assets)
    ins: list[str] = []
    g, tail = "", ""
    n = len(assets)
    for i, a in enumerate(assets):
        d = a.duration or 3.0
        ins += ["-loop", "1", "-t", f"{d:.3f}", "-i", a.path] if a.kind == "image" else ["-i", a.path]
        g += f"[{i}:v:0]{_fit(W, H, o['fit'])},setsar=1,fps={fps:.6f},format=yuv420p,setpts=PTS-STARTPTS[v{i}];"
        if sound:
            g += (f"[{i}:a:0]aresample=48000:async=1,aformat=channel_layouts=stereo,apad,atrim=0:{d:.6f},asetpts=PTS-STARTPTS[a{i}];" if a.has_audio else f"anullsrc=r=48000:cl=stereo,atrim=0:{d:.6f}[a{i}];")
        tail += f"[v{i}]" + (f"[a{i}]" if sound else "")
    g += f"{tail}concat=n={n}:v=1:a={int(sound)}[v]" + ("[a]" if sound else "")
    _ff([*ins, "-filter_complex", g, "-map", "[v]", *(["-map", "[a]"] if sound else []), *_encode(None, dest.suffix.lower(), o["crf"], sound)], dest, total, progress, cancelled)
    diff = sorted({f"{a.width}x{a.height} {a.fps:.4g}fps" if a.kind == "video" else f"picture {a.width}x{a.height}" for a in assets})
    return _facts(dest, joined=n, how=f"encoded, everything brought to {W}x{H} at {fps:.4g} fps", inputs=diff)


def _fit(W: int, H: int, fit: str, color: str = "black") -> str:
    if fit == "cover":
        return f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
    if fit == "fill":
        return f"scale={W}:{H}:flags=lanczos"
    if fit != "contain":
        raise UserError(f"fit {fit!r}", "Use contain, cover or fill")
    return f"scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={color}"


def _preset_options() -> set[str]:
    return {"crf", "mbps_1080", "maxrate", "kbps", "target_mb", "scale", "width", "height", "short_side", "max_side", "fps", "fps_max", "audio_kbps", "lufs", "no_audio", "alpha", "speed", "hdr", "profile", "metadata", "loop"}


def _convert(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    from ..render.export import PRESETS, export

    _need(a, "video", "audio")
    name = o.pop("preset")
    if name not in PRESETS:
        by_ext = {".mp4": "h264", ".mov": "prores", ".webm": "webm", ".gif": "gif", ".mp3": "mp3", ".wav": "wav", ".m4a": "m4a", ".flac": "flac"}
        raise UserError(f"Unknown preset {name!r}", f"Presets: {', '.join(PRESETS)}. By extension: {', '.join(f'{k} {v}' for k, v in by_ext.items())}")
    p = PRESETS[name]
    if output and Path(output).suffix and Path(output).suffix.lower() != "." + p["ext"] and p["codec"] not in ("png", "jpg"):
        fits = [k for k, v in PRESETS.items() if "." + v["ext"] == Path(output).suffix.lower()]
        raise UserError(f"Preset {name} writes .{p['ext']}, not {Path(output).suffix}", f"For that extension use: {', '.join(fits[:10])}" if fits else None)
    if a.kind == "audio" and p["codec"] != "audio":
        raise UserError(f"{a.name} has no picture and {name} is a video preset", "Use mp3, m4a, wav, flac or podcast")
    if p["codec"] == "audio" and not a.has_audio:
        raise UserError(f"{a.name} has no sound")
    dest = _dest(a, output, name, "." + p["ext"])
    W, H = _even(a.width or 1920), _even(a.height or 1080)
    c = Clip(id="c_src", kind="audio" if a.kind == "audio" else "video", asset=a.id, duration=a.duration, fit="fill")
    track = Track(id="v1", type="audio" if a.kind == "audio" else "video", clips=[c])
    seq = Sequence(id="main", width=W, height=H, fps=a.fps or 30, duration=a.duration, background="#00000000" if a.has_alpha else "#000000", tracks=[track])
    if p.get("lufs") is None and "lufs" not in o:
        seq.loudness = None  # a plain conversion keeps the level as it was
    doc = Project(id="quick", name=a.name, active="main", assets={a.id: a}, sequences={"main": seq})
    r = export(doc, "main", str(dest), name, o, progress=progress, cancelled=cancelled)
    r["was"] = f"{a.width}x{a.height} {a.info.get('codec')}, {a.size_bytes / 1e6:.2f} MB" if a.kind == "video" else f"{a.info.get('codec')}, {a.size_bytes / 1e6:.2f} MB"
    return r


def _extract_audio(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video", "audio")
    if not a.has_audio:
        raise UserError(f"{a.name} has no sound")
    streams = a.info.get("audio") or [{"codec": a.info.get("codec")}]
    n = int(o["stream"])
    if not 0 <= n < len(streams):
        raise UserError(f"{a.name} has {len(streams)} audio stream{'s' * (len(streams) != 1)}, so stream {n} does not exist")
    f = (o["format"] or (Path(output).suffix[1:] if output and Path(output).suffix else "")).lower().lstrip(".")
    codec = str(streams[n]["codec"])
    s, e = _span(a, o["start"], o["end"])
    if not f:  # keep the sound as it is when a common container exists
        f = {"aac": "m4a", "mp3": "mp3", "opus": "opus", "vorbis": "ogg", "flac": "flac"}.get(codec, "wav")
    if f not in AUDIO_OUT:
        raise UserError(f"Cannot write {f!r} audio", f"Formats: {', '.join(AUDIO_OUT)}")
    dest = _dest(a, output, "audio", f".{f}", {f".{x}" for x in AUDIO_OUT})
    copy = {"m4a": "aac", "aac": "aac", "mp3": "mp3", "opus": "opus", "ogg": "vorbis", "flac": "flac"}.get(f) == codec and o["start"] is None and o["end"] is None
    _ff(["-ss", f"{s:.6f}", "-i", a.path, "-t", f"{e - s:.6f}", "-map", f"0:a:{n}", "-vn", *(["-c:a", "copy"] if copy else AUDIO_OUT[f])], dest, e - s, progress, cancelled)
    return _facts(dest, how="copied without quality loss" if copy else f"converted from {codec}")


def _replace_audio(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video")
    if not o["audio"]:
        raise UserError("replace_audio needs options.audio: the path of the new sound", '"keep_original_db": -12 keeps the old sound underneath')
    b = probe(o["audio"])
    if not b.has_audio:
        raise UserError(f"{b.name} has no sound")
    dest = _dest(a, output, "audio", _container(a), VIDEO_OUT)
    off = float(o["offset"])
    chain = [f"volume={float(o['gain_db'])}dB", "aresample=48000", "aformat=channel_layouts=stereo"]
    if off > 0:
        chain.append(f"adelay={round(off * 1000)}:all=1")
    elif off < 0:
        chain.insert(0, f"atrim=start={-off},asetpts=PTS-STARTPTS")
    chain += ["apad", f"atrim=0:{a.duration:.6f}"]
    if o["fade_out"]:
        chain.append(f"afade=t=out:st={max(0.0, a.duration - float(o['fade_out'])):.3f}:d={float(o['fade_out']):.3f}")
    g = f"[1:a:0]{','.join(chain)}[n]"
    under = o["keep_original_db"]
    mix = under is not None and a.has_audio
    if under is not None and mix:
        g += f";[0:a:0]volume={float(under)}dB,aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{a.duration:.6f}[o];[o][n]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=0[a]"
    ac = ["-c:a", "libopus", "-b:a", "160k"] if dest.suffix.lower() == ".webm" else ["-c:a", "aac", "-b:a", "256k"]
    _ff(["-i", a.path, *(["-stream_loop", "-1"] if o["loop"] else []), "-i", b.path, "-filter_complex", g, "-map", "0:v:0", "-map", "[a]" if mix else "[n]", "-c:v", "copy", *ac, "-t", f"{a.duration:.6f}", *(["-movflags", "+faststart"] if dest.suffix.lower() in (".mp4", ".mov") else [])], dest, a.duration, progress, cancelled)
    short = a.duration - (b.duration + off)
    return _facts(dest, how=f"picture copied unchanged, sound from {b.name}" + (f" over the original at {o['keep_original_db']} dB" if mix else ""), note=f"the new sound ends {short:.1f}s before the picture (loop: true repeats it)" if short > 0.3 and not o["loop"] else None)


def _gif(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video")
    s, e = _span(a, o["start"], o["end"])
    sp = float(o["speed"])
    fps = 100 / max(2, round(100 / min(float(o["fps"]), 50, (a.fps or 30) * sp)))  # GIF delays are whole hundredths of a second
    if (e - s) / sp * fps > 3000:
        raise UserError(f"That GIF would have {(e - s) / sp * fps:.0f} frames", "Give start and end, or use convert with preset webp or web")
    dest = _dest(a, output, "clip", ".gif", {".gif"})
    w = min(int(o["width"] or a.width), a.width)
    colors = int(np.clip(int(o["colors"]), 4, 256))
    note = None
    for _ in range(6):
        vf = f"setpts=PTS/{sp},fps={fps:.6f},scale={w}:-1:flags=lanczos,split[x][y];[x]palettegen=max_colors={colors}:stats_mode=diff[p];[y][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
        _ff(["-ss", f"{s:.6f}", "-t", f"{e - s:.6f}", "-i", a.path, "-filter_complex", f"[0:v:0]{vf}", "-loop", str(int(o["loop"]))], dest, (e - s) / sp, progress, cancelled)
        mb = dest.stat().st_size / 1e6
        if not o["max_mb"] or mb <= float(o["max_mb"]) or w < 80:
            break
        w = max(64, int(w * max(0.5, min(0.9, math.sqrt(float(o["max_mb"]) / mb) * 0.97))))
        note = f"width lowered to {w} px to stay under {o['max_mb']} MB"
    return _facts(dest, frames=round((e - s) / sp * fps), note=note)


def _shots(a: Asset, times: list[float]) -> list[np.ndarray]:
    from ..media.decode import ReaderPool

    pool = ReaderPool(1)
    try:
        r = pool.get(a.path, "quick", cache=4)
        out = []
        for t in times:
            im = r.frame(min(max(0.0, t), max(0.0, a.duration - 0.5 / (a.fps or 30)))).to_ndarray(format="rgba")
            if a.rotation:
                im = np.rot90(im, {90: 1, 180: 2, 270: 3}[a.rotation])
            sar = a.info.get("sar")
            if sar:
                import cv2

                im = cv2.resize(im, (a.width, a.height), interpolation=cv2.INTER_AREA)
            out.append(np.ascontiguousarray(im))
        return out
    finally:
        pool.close()


def _frame(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    from ..media.images import save_image
    from . import visual as vis
    from .engine import jpeg

    _need(a, "video")
    t = parse_time(o["time"], a.fps or 30, a.duration)
    if not 0 <= t <= a.duration:
        raise UserError(f"{t:.2f}s is outside {a.name}, which is {a.duration:.2f}s long")
    dest = _dest(a, output, f"{t:.2f}s".replace(".", "_"), ".png", {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".avif", ".heic"})
    im = _shots(a, [t])[0]
    if o["width"]:
        im = vis.fit(im, int(o["width"]), 100000)
    save_image(im.astype(np.float32) / 255, str(dest), int(o["quality"]))
    return {**_facts(dest, time=round(t, 3)), "_pics": [(jpeg(vis.over_checker(vis.fit(im, 1000, 1000))), "image/jpeg")]}


def _loop_check(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    """How the last frame of a file leads into its first."""
    from ..render.loops import check_file

    _need(a, "video")
    return {"file": a.path, "seconds": round(a.duration, 3), **check_file(a.path)}


def _speed(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video", "audio")
    if not o["factor"] or not 0.05 <= float(o["factor"]) <= 100:
        raise UserError("speed needs a factor from 0.05 to 100", '{"factor": 2} is twice as fast, 0.5 is half speed')
    k = float(o["factor"])
    parts = []
    q = k
    while q > 2.0001:
        parts.append(2.0)
        q /= 2
    while q < 0.4999:
        parts.append(0.5)
        q /= 0.5
    parts.append(q)
    af = f"rubberband=tempo={k}:pitchq=quality" if o["keep_pitch"] and 0.1 <= k <= 8 else ",".join(f"atempo={x:.6f}" for x in parts) if o["keep_pitch"] else f"aresample=48000,asetrate={round(48000 * k)},aresample=48000"
    if a.kind == "audio":
        dest = _dest(a, output, f"{k:g}x", Path(a.path).suffix.lower() if Path(a.path).suffix.lower()[1:] in AUDIO_OUT else ".wav")
        _ff(["-i", a.path, "-af", af, *AUDIO_OUT.get(dest.suffix[1:].lower(), [])], dest, a.duration / k, progress, cancelled)
        return _facts(dest, factor=k)
    dest = _dest(a, output, f"{k:g}x", _container(a), VIDEO_OUT)
    fps = a.fps or 30
    vf = f"setpts=PTS/{k}" + (f",minterpolate=fps={fps:.6f}:mi_mode=mci:mc_mode=aobmc:vsbmc=1" if o["smooth"] and k < 1 else f",fps={fps:.6f}")
    au = ["-af", af] if a.has_audio else []
    _ff(["-i", a.path, "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf, *au, *_encode(a, dest.suffix.lower(), o["crf"], a.has_audio)], dest, a.duration / k, progress, cancelled)
    return _facts(dest, factor=k, was=f"{a.duration:.3f}s")


def _resize(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    from ..core.color import parse_color, to_hex

    _need(a, "video")
    w, h = o["width"], o["height"]
    if not w and not h:
        raise UserError("resize needs width, height or both", '{"height": 720}; with both, fit is contain, cover or fill')
    for v in (w, h):
        if v and not 16 <= int(v) <= 8192:
            raise UserError(f"{v} px is out of range (16 to 8192)")
    W, H = _even(w or h * a.width / a.height), _even(h or w * a.height / a.width)
    dest = _dest(a, output, f"{W}x{H}", _container(a), VIDEO_OUT)
    vf = _fit(W, H, o["fit"], "0x" + to_hex(parse_color(o["background"]))[1:7]) if w and h else f"scale={W}:{H}:flags=lanczos"
    _ff(["-i", a.path, "-map", "0:v:0", "-map", "0:a?", "-vf", f"{vf},setsar=1", *_encode(a, dest.suffix.lower(), o["crf"], a.has_audio)], dest, a.duration, progress, cancelled)
    return _facts(dest, was=f"{a.width}x{a.height}", note=f"enlarged {W / a.width:.1f}x, which adds no detail" if W > a.width * 1.3 else None)


def _rotate(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    _need(a, "video")
    d = float(o["degrees"]) % 360
    flip = o["flip"]
    if flip not in (None, "horizontal", "vertical"):
        raise UserError(f"flip {flip!r}", "Use horizontal or vertical")
    if flip and "degrees" in o and o["degrees"] == OPTIONS["rotate"]["degrees"]:
        d = 0.0  # a flip alone does not turn
    dest = _dest(a, output, "flipped" if flip and not d else f"rot{d:g}", _container(a), VIDEO_OUT)
    if d % 90 == 0 and not flip and not o["exact"] and dest.suffix.lower() in (".mp4", ".mov", ".m4v") and Path(a.path).suffix.lower() in (".mp4", ".mov", ".m4v"):
        if d == 0:
            raise UserError("0 degrees changes nothing")
        # ffmpeg counts anticlockwise and replaces the present tag, so the two add up
        turn = (a.rotation - d) % 360
        _ff(["-display_rotation:v:0", f"{turn:g}", "-i", a.path, "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-movflags", "+faststart"], dest, a.duration, progress, cancelled)
        return _facts(dest, was=f"{a.width}x{a.height}", how="turned by a rotation tag, without re-encoding (exact: true turns the pixels, for players that ignore the tag)")
    vf = [] if d == 0 else [{90: "transpose=clock", 180: "hflip,vflip", 270: "transpose=cclock"}[int(d)]] if d % 90 == 0 else [f"rotate={math.radians(d)}:ow='2*ceil(rotw({math.radians(d)})/2)':oh='2*ceil(roth({math.radians(d)})/2)':c=black"]
    if flip:
        vf.append("hflip" if flip == "horizontal" else "vflip")
    _ff(["-i", a.path, "-map", "0:v:0", "-map", "0:a?", "-vf", ",".join(vf), *_encode(a, dest.suffix.lower(), o["crf"], a.has_audio)], dest, a.duration, progress, cancelled)
    return _facts(dest, was=f"{a.width}x{a.height}", how="pixels turned, re-encoded at near-lossless quality")


def _contact_sheet(eng: Engine, a: Asset, output: str | None, o: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
    from ..media.images import save_image
    from . import visual as vis
    from .engine import jpeg

    _need(a, "video")
    n = int(o["count"])
    if not 1 <= n <= 200:
        raise UserError(f"count {n} is out of range (1 to 200)")
    ts = [(i + 0.5) * a.duration / n for i in range(n)]
    cols = int(o["columns"] or max(1, round(math.sqrt(n * a.height / a.width * 1.6))))
    cw = max(80, (int(o["width"]) - 4 * (cols - 1)) // cols)
    fr = []
    for i in range(0, n, 16):  # few full frames in memory at a time
        fr += [np.ascontiguousarray(vis.fit(x, cw, 100000)) for x in _shots(a, ts[i : i + 16])]
        progress(min(0.95, (i + 16) / n), "reading frames")
    sh = vis.sheet(fr, [fmt(t) for t in ts] if o["times"] else [], int(o["width"]), 100000, cols)
    if output is None:  # a look at the footage, not a deliverable: keep it out of the person's folder
        from ..core.paths import cache_dir

        output = str(cache_dir("sheets") / f"{Path(a.path).stem}-sheet.jpg")
        Path(output).unlink(missing_ok=True)
    dest = _dest(a, output, "sheet", ".jpg", {".jpg", ".jpeg", ".png", ".webp"})
    save_image(sh.astype(np.float32) / 255, str(dest), 90)
    return {**_facts(dest, frames=n, columns=cols), "_pics": [(jpeg(vis.fit(sh, 1500, 1500)), "image/jpeg")]}
