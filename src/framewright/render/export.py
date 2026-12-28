"""Rendering to files: parallel chunk workers, chunk cache, every common delivery format."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..audio.engine import AudioEngine
from ..audio.source import write_wav
from ..core import transcript, written
from ..core.errors import UserError
from ..core.model import Project, Sequence
from ..core.paths import cache_dir, ffmpeg
from ..core.timecode import to_frame
from ..media.shown import covers_for
from . import covers

# Bump when a rendering change makes cached chunks stale.
def _code_stamp() -> str:
    """Changes whenever code that draws changes, so cached chunks never outlive it. Shaders have a stamp of their own."""
    root = Path(__file__).resolve().parents[1]
    fs = [f for d in ("render", "library", "core") for f in sorted((root / d).glob("*.py"))]
    return hashlib.sha1(b"".join(f.read_bytes() for f in fs)).hexdigest()[:12]


RENDER_VERSION = f"{__version__}-{_code_stamp()}"

PRESETS: dict[str, dict[str, Any]] = {
    # delivery
    "h264": {"desc": "MP4 H.264, visually lossless-ish. The default.", "codec": "h264", "ext": "mp4", "crf": 17},
    "h264_fast": {"desc": "MP4 H.264 on the media engine: fastest, slightly larger", "codec": "h264_hw", "ext": "mp4", "mbps_1080": 16},
    "draft": {"desc": "Half-size quick look", "codec": "h264_hw", "ext": "mp4", "mbps_1080": 5, "scale": 0.5},
    "hevc": {"desc": "MP4 HEVC 10-bit, smaller files", "codec": "hevc_hw", "ext": "mp4", "mbps_1080": 9},
    "hevc_hq": {"desc": "MP4 HEVC 10-bit software encode, best quality per byte", "codec": "hevc", "ext": "mp4", "crf": 18},
    "hdr10": {"desc": "HEVC 10-bit HDR10 (PQ, Rec.2020)", "codec": "hevc", "ext": "mp4", "crf": 16, "hdr": "pq"},
    "hlg": {"desc": "HEVC 10-bit HLG HDR", "codec": "hevc", "ext": "mp4", "crf": 16, "hdr": "hlg"},
    "av1": {"desc": "MP4 AV1 10-bit, smallest", "codec": "av1", "ext": "mp4", "crf": 26},
    "prores": {"desc": "ProRes 422 HQ master", "codec": "prores", "ext": "mov", "profile": 3},
    "prores_lt": {"desc": "ProRes 422 LT", "codec": "prores", "ext": "mov", "profile": 1},
    "prores_4444": {"desc": "ProRes 4444 with transparency", "codec": "prores", "ext": "mov", "profile": 4, "alpha": True},
    "webm": {"desc": "WebM VP9", "codec": "vp9", "ext": "webm", "crf": 26},
    "webm_alpha": {"desc": "WebM VP9 with transparency, for the web", "codec": "vp9", "ext": "webm", "crf": 24, "alpha": True},
    "dnxhr": {"desc": "DNxHR HQ master for Avid", "codec": "dnxhr", "ext": "mov"},
    "dnxhr_mxf": {"desc": "DNxHR HQ in an MXF file, for Avid and broadcast ingest", "codec": "dnxhr", "ext": "mxf"},
    "gif": {"desc": "Animated GIF with a tuned palette", "codec": "gif", "ext": "gif", "fps": 15, "max_side": 640},
    "webp": {"desc": "Animated WebP", "codec": "webp", "ext": "webp", "fps": 20, "max_side": 720},
    "apng": {"desc": "Animated PNG with transparency", "codec": "apng", "ext": "png", "fps": 20, "max_side": 720, "alpha": True},
    "png_sequence": {"desc": "Numbered PNG frames with transparency", "codec": "png", "ext": "png", "alpha": True},
    "jpg_sequence": {"desc": "Numbered JPEG frames", "codec": "jpg", "ext": "jpg"},
    # platforms
    "youtube": {"desc": "YouTube: H.264 high bitrate, -14 LUFS", "codec": "h264", "ext": "mp4", "crf": 16, "lufs": -14, "audio_kbps": 320},
    "youtube_4k": {"desc": "YouTube upscaled to 2160p, which gets a better codec", "codec": "hevc_hw", "ext": "mp4", "mbps_1080": 14, "height": 2160, "lufs": -14, "audio_kbps": 320},
    "shorts": {"desc": "YouTube Shorts 1080x1920", "codec": "h264", "ext": "mp4", "crf": 16, "maxrate": 14, "short_side": 1080, "lufs": -14, "audio_kbps": 192},
    "tiktok": {"desc": "TikTok 1080x1920", "codec": "h264", "ext": "mp4", "crf": 17, "maxrate": 10, "short_side": 1080, "lufs": -14, "audio_kbps": 192, "fps_max": 60},
    "reels": {"desc": "Instagram Reels / Stories 1080x1920", "codec": "h264", "ext": "mp4", "crf": 17, "maxrate": 8, "short_side": 1080, "lufs": -14, "audio_kbps": 192, "fps_max": 30},
    "instagram_feed": {"desc": "Instagram feed", "codec": "h264", "ext": "mp4", "crf": 17, "maxrate": 8, "short_side": 1080, "lufs": -14, "audio_kbps": 192, "fps_max": 30},
    "x": {"desc": "X / Twitter", "codec": "h264", "ext": "mp4", "crf": 18, "maxrate": 12, "lufs": -14, "audio_kbps": 192, "fps_max": 60},
    "linkedin": {"desc": "LinkedIn, at most 1920 px on the long side", "codec": "h264", "ext": "mp4", "crf": 18, "maxrate": 12, "max_side": 1920, "lufs": -14, "audio_kbps": 192},
    "facebook": {"desc": "Facebook", "codec": "h264", "ext": "mp4", "crf": 18, "maxrate": 12, "lufs": -14, "audio_kbps": 192},
    "whatsapp": {"desc": "Small enough to send: 720p, low bitrate", "codec": "h264", "ext": "mp4", "crf": 26, "maxrate": 2.5, "short_side": 720, "audio_kbps": 128},
    "discord_10mb": {"desc": "Fits under 10 MB", "codec": "h264", "ext": "mp4", "target_mb": 9.5, "short_side": 720, "audio_kbps": 96},
    "email": {"desc": "Fits under 20 MB", "codec": "h264", "ext": "mp4", "target_mb": 19, "short_side": 720, "audio_kbps": 128},
    "vimeo": {"desc": "Vimeo high quality", "codec": "h264", "ext": "mp4", "crf": 15, "audio_kbps": 320},
    "app_preview": {"desc": "App Store app preview: the exact size for iPhone, iPad, Mac or Vision by the shape of the sequence, H.264 at 11 Mbps, up to 30 fps, always with a stereo track (silent if there is no sound); 15 to 30 s", "codec": "h264", "ext": "mp4", "kbps": 11000, "level": "4.0", "fps_max": 30, "lufs": -14, "audio_kbps": 256, "silent_audio": True, "place": ""},
    "broadcast": {"desc": "ProRes 422 HQ at -23 LUFS (EBU R128)", "codec": "prores", "ext": "mov", "profile": 3, "lufs": -23},
    "web": {"desc": "Small web hero video, faststart, no audio", "codec": "h264", "ext": "mp4", "crf": 24, "no_audio": True},
    "landing": {"desc": "A loop for a page, all in one: silent MP4 and WebM for desktop and phone under max_kb (700), still pictures, ready HTML; the seam is measured. Options: max_kb, width, phone=<sequence>, phone_width, second=webm|av1|none, alt, url_base, name", "codec": "landing", "ext": "mp4"},
    # audio only
    "wav": {"desc": "24-bit WAV", "codec": "audio", "ext": "wav"},
    "mp3": {"desc": "MP3 320k", "codec": "audio", "ext": "mp3"},
    "m4a": {"desc": "AAC 256k", "codec": "audio", "ext": "m4a"},
    "flac": {"desc": "FLAC lossless", "codec": "audio", "ext": "flac"},
    "wav_51": {"desc": "24-bit WAV with 5.1 surround (FL FR FC LFE BL BR)", "codec": "audio", "ext": "wav", "audio_channels": "5.1"},
    "surround": {"desc": "H.264 with 5.1 surround sound at -23 LUFS, for TV and home cinema", "codec": "h264", "ext": "mp4", "crf": 16, "audio_kbps": 448, "audio_channels": "5.1", "lufs": -23},
    "podcast": {"desc": "MP3 at -16 LUFS", "codec": "audio", "ext": "mp3", "lufs": -16},
}  # fmt: skip


def video_args(o: dict[str, Any], w: int, h: int, fps: float) -> list[str]:
    """Encoder arguments for ffmpeg."""
    c = o["codec"]
    px = w * h / (1920 * 1080)
    rate = max(1.0, fps / 30) ** 0.6
    g = ["-g", str(max(1, round(fps * 2)))]
    tag709 = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    if c == "h264":
        a = ["-c:v", "libx264", "-preset", o.get("speed", "medium"), "-crf", str(o.get("crf", 18)), "-pix_fmt", "yuv420p", "-profile:v", "high", *g, *tag709]
        if o.get("kbps"):
            a = ["-c:v", "libx264", "-preset", o.get("speed", "medium"), "-b:v", f"{int(o['kbps'])}k", "-maxrate", f"{int(o['kbps'] * 1.3)}k", "-bufsize", f"{int(o['kbps'] * 2)}k", "-pix_fmt", "yuv420p", "-profile:v", "high", *g, *tag709]
        elif o.get("maxrate"):
            a += ["-maxrate", f"{o['maxrate']}M", "-bufsize", f"{o['maxrate'] * 2}M"]
        return [*a, "-level:v", o["level"]] if o.get("level") and px <= 1.01 else a
    if c == "h264_hw":
        return ["-c:v", "h264_videotoolbox", "-b:v", f"{max(0.8, o.get('mbps_1080', 14) * px**0.8 * rate):.2f}M", "-profile:v", "high", "-allow_sw", "1", "-pix_fmt", "nv12", *g, *tag709]
    if c == "hevc_hw":
        return ["-c:v", "hevc_videotoolbox", "-b:v", f"{max(0.6, o.get('mbps_1080', 9) * px**0.8 * rate):.2f}M", "-profile:v", "main10", "-tag:v", "hvc1", "-allow_sw", "1", "-pix_fmt", "p010le", *g, *tag709]
    if c == "hevc":
        base = ["-c:v", "libx265", "-preset", o.get("speed", "medium"), "-crf", str(o.get("crf", 19)), "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", *g]
        if o.get("hdr"):
            pq = o["hdr"] == "pq"
            trc = "smpte2084" if pq else "arib-std-b67"
            x = f"colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc:range=limited:repeat-headers=1:log-level=error"
            if pq:
                x += ":hdr10=1:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400"
            return [*base, "-x265-params", x, "-color_primaries", "bt2020", "-color_trc", trc, "-colorspace", "bt2020nc", "-color_range", "tv"]
        return [*base, "-x265-params", "log-level=error", *tag709]
    if c == "av1":
        return ["-c:v", "libsvtav1", "-preset", "6", "-crf", str(o.get("crf", 28)), "-pix_fmt", "yuv420p10le", "-svtav1-params", "tune=0", *g, *tag709]
    if c == "prores":
        p = o.get("profile", 3)
        return ["-c:v", "prores_ks", "-profile:v", str(p), "-vendor", "apl0", "-pix_fmt", "yuva444p10le" if p >= 4 else "yuv422p10le", *(["-alpha_bits", "16"] if p >= 4 else []), *tag709]
    if c == "vp9":
        return ["-c:v", "libvpx-vp9", "-crf", str(o.get("crf", 28)), "-b:v", "0", "-row-mt", "1", "-cpu-used", "3", "-pix_fmt", "yuva420p" if o.get("alpha") else "yuv420p", *(["-auto-alt-ref", "0"] if o.get("alpha") else []), *g, *tag709]
    if c == "dnxhr":
        return ["-c:v", "dnxhd", "-profile:v", "dnxhr_hq", "-pix_fmt", "yuv422p", *tag709]
    raise UserError(f"Unknown codec {c!r}")


def rate(fps: float) -> str:
    """Exact frame rate for ffmpeg: NTSC rates as fractions of 1001."""
    n = round(fps * 1.001)
    return f"{n * 1000}/1001" if abs(fps - n / 1.001) < 0.004 and abs(fps - round(fps)) > 1e-6 else f"{fps:.6f}".rstrip("0").rstrip(".")


def workers_for(n: int | None = None) -> int:
    import psutil

    if n:
        return max(1, n)
    cores = os.cpu_count() or 8
    free = psutil.virtual_memory().available / 1e9
    busy = os.getloadavg()[0] / cores
    want = max(2, cores // 3) if busy < 1.5 else 2
    return max(1, min(want, int(free / 1.6), 10))


# --------------------------------------------------------------------------- chunk fingerprints


def _asset_key(doc: Project, aid: str) -> list[Any]:
    a = doc.assets.get(aid)
    if a is None:
        return [aid]
    cs = covers_for(doc, a)
    return [a.path, a.mtime, a.color, a.interpret, a.info.get("sar"), *([covers.stamp(cs)] if cs else [])]


def _refs(o: Any, doc: Project, acc: set[str]) -> None:
    if isinstance(o, dict):
        for v in o.values():
            _refs(v, doc, acc)
    elif isinstance(o, list):
        for v in o:
            _refs(v, doc, acc)
    elif isinstance(o, str) and (o in doc.assets or o in doc.sequences or o in doc.tracks_data):
        acc.add(o)


def fingerprint(doc: Project, seq: Sequence, a: float, b: float, extra: Any, reactive_key: str) -> str:
    """Hash of everything that can influence the picture between a and b."""
    from .compositor import scene

    margin = 2.0 / seq.fps
    reach = max((x.duration for tr in seq.tracks if tr.type == "video" for c in tr.clips for x in (c.transition_in, c.transition_out) if x), default=0.0)  # an overlay that leaves with its shot shows a little beyond its own end
    mattes = {c.matte.clip for tr in seq.tracks for c in tr.clips if c.matte and c.matte.clip}
    clips: list[Any] = []
    text = ""
    for tr in seq.tracks:
        if tr.type != "video":
            continue
        drawn = sorted((c for c in tr.clips if c.enabled and c.id not in mattes), key=lambda c: c.start)  # as the compositor sees the track
        head = tr.model_dump(mode="json", exclude={"clips", "audio_fx", "gain_db", "pan", "duck", "bus", "muted"}, exclude_defaults=True)
        near = []
        for i, c in enumerate(tr.clips):
            pad = max(reach, *(x.duration for x in (c.transition_in, c.transition_out) if x), 0.0) + margin
            nxt = tr.clips[i + 1] if i + 1 < len(tr.clips) else None
            if nxt and nxt.transition_in:
                pad = max(pad, nxt.transition_in.duration + margin)
            keep = c.start - pad < b and c.end + pad > a
            if keep or c.kind == "null":
                d = c.model_dump(mode="json", exclude={"audio", "name", "note", "label", "group", "ties", "made"}, exclude_defaults=True)
                if c.kind == "captions" and c.captions and "expr" not in str(d.get("transform")) and not any(q.kind == "sequence" for t2 in seq.tracks for q in t2.clips):
                    # the lines themselves are added below; here only what shapes them inside this range
                    d["captions"] = {"colors": c.captions.speaker_colors, "hide": [h for h in c.captions.hide if h[0] < b + margin and h[1] > a - margin]}
                    if c.end > b + 3:
                        d.pop("duration", None)
                if c.transition_in or c.transition_out:  # these decide which overlays travel along
                    at = next((k for k, q in enumerate(drawn) if q is c), -1)
                    d["scenes"] = [scene(drawn, k, seq.fps) for k in (at - 1, at) if k >= 0]
                near.append(d)
        clips.append([head, near])
    text = json.dumps(clips, sort_keys=True)
    parents = {q for tr in seq.tracks for c in tr.clips for q in [c.parent, c.matte.clip if c.matte else None, (c.follow or {}).get("clip")] if q}
    for p in sorted(parents):
        hit = seq.find(p)
        if hit:
            text += hit[1].model_dump_json(exclude_defaults=True)
    shot = seq.model_dump_json(include={"effects", "camera"}, exclude_defaults=True)
    others: list[Any] = []
    if "clip(" in text or "clip(" in shot:  # expressions that read other clips, wherever those are
        from ..core.links import linked

        others = [linked(seq, json.dumps(clips)), linked(seq, shot)]
    refs: set[str] = set()
    _refs(others, doc, refs)
    todo: list[Any] = [json.loads(text) if text.startswith("[") and not parents else json.loads(json.dumps(clips))]
    _refs(todo, doc, refs)
    _refs([seq.model_dump(mode="json", include={"effects", "camera"})], doc, refs)
    done: set[str] = set()
    dep: list[Any] = []
    if '"html"' in text:  # a page may open any file of the project
        dep += [_asset_key(doc, a.id) for a in doc.assets.values() if a.covers]
    while refs - done:
        r = sorted(refs - done)[0]
        done.add(r)
        if r in doc.assets:
            dep.append(_asset_key(doc, r))
        elif r in doc.sequences:
            d = doc.sequences[r].model_dump(mode="json", exclude_defaults=True)
            dep.append(d)
            _refs(d, doc, refs)
        else:
            dep.append(hashlib.sha1(json.dumps(doc.tracks_data[r]).encode()).hexdigest())
            _refs(doc.tracks_data[r].get("asset"), doc, refs)
    if '"live"' in text:
        from .burnin import stamp

        dep.append(stamp(doc, seq, a - margin, b + margin))
    cap = "captions" in text
    from ..library.captions import resolve_style

    if cap and "sequence" not in text:  # exactly the lines on screen here, so sound edits and far-away words re-render nothing
        from ..library.captions import pages_for

        for tr in seq.tracks:
            for c in tr.clips:
                if c.kind == "captions" and c.enabled and tr.type == "video" and c.start < b + margin and c.end > a - margin:
                    pages, style = pages_for(doc, seq, c)
                    dep.append([c.id, style, [[p.start, p.end, [w.model_dump(mode="json") for w in p.words]] for p in pages if p.start < b + margin and p.end > a - margin]])
        if any(style.get("beside") for _, style, _ in (q for q in dep if isinstance(q, list) and len(q) == 3 and isinstance(q[1], dict))):
            dep.append(_faces(doc))  # the lines stand beside a face, on one side for a whole shot
            dep.append([[p.start, p.end, [w.text for w in p.words]] for tr in seq.tracks for c in tr.clips if c.kind == "captions" and c.enabled for p in pages_for(doc, seq, c)[0]])
    elif cap:
        if any(c.captions and resolve_style(c.captions, doc).get("beside") for q in doc.sequences.values() for t in q.tracks for c in t.clips):
            dep.append(_faces(doc))
        speech = [[t.id, t.muted, t.solo, [x.model_dump(mode="json", include={"asset", "start", "duration", "src_in", "retime", "enabled", "sequence"}, exclude_defaults=True) for x in t.clips if x.start < b + 30 and x.end > a - 30]] for t in seq.tracks]
        dep.append([transcript.stamp(doc), speech, doc.brand.get("caption_styles")])
    whole = [
        RENDER_VERSION, seq.width, seq.height, seq.fps, seq.background, seq.model_dump(mode="json", include={"effects", "camera"}, exclude_defaults=True),
        round(a, 6), round(b, 6), text, dep, [extra, others] if others else extra, reactive_key if "audio(" in text or "audio(" in json.dumps(dep) or "beat_" in text else "", _shader_stamp(),
    ]  # fmt: skip
    return hashlib.sha1(json.dumps(whole, sort_keys=True, default=str).encode()).hexdigest()


def _faces(doc: Project) -> str:
    return hashlib.sha1(json.dumps({k: d for k, d in doc.tracks_data.items() if d.get("kind") == "face"}, sort_keys=True).encode()).hexdigest()


_stamps: dict[tuple[Any, ...], str] = {}


def _shader_stamp() -> str:
    from .registry import registry

    st = registry().stamp
    if st not in _stamps:
        _stamps.clear()
        _stamps[st] = hashlib.sha1(repr(st).encode()).hexdigest()[:12]
    return _stamps[st]


# --------------------------------------------------------------------------- worker side


class ChunkEncoder:
    """Feeds raw frames to one ffmpeg process."""

    def __init__(self, path: str, w: int, h: int, fps: float, args: list[str], pix: str):
        self.path = path
        matrix = ["-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"] if pix.startswith("rgba") else []
        if pix == "rgba64le" and "bt2020nc" in args:
            matrix = ["-vf", "scale=out_color_matrix=bt2020nc:out_range=tv:flags=accurate_rnd+full_chroma_int"]
        inp = ["-color_range", "tv", "-colorspace", "bt709"] if pix == "nv12" else []
        # the encoder believes what the frames say, and raw frames say nothing: without these the file is marked "unknown", and players guess
        inp += [x for k in ("-color_primaries", "-color_trc") if k in args for x in (k, args[args.index(k) + 1])]
        self.p = subprocess.Popen(
            [ffmpeg(), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", rate(fps), *inp, "-i", "-", *matrix, *args, path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        self.q: queue.Queue[Any] = queue.Queue(6)
        self.err: str | None = None
        self.t = threading.Thread(target=self._pump, daemon=True)
        self.t.start()

    def _pump(self) -> None:
        assert self.p.stdin
        while True:
            a = self.q.get()
            if a is None:
                break
            if self.err is None:
                try:
                    self.p.stdin.write(memoryview(a).cast("B"))
                except (BrokenPipeError, OSError):
                    self.err = "encoder closed its input"

    def write(self, a: np.ndarray) -> None:
        self.q.put(np.ascontiguousarray(a))

    def close(self) -> None:
        self.q.put(None)
        self.t.join()
        assert self.p.stdin and self.p.stderr
        try:
            self.p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        msg = self.p.stderr.read().decode(errors="replace").strip()
        if self.p.wait() != 0 or self.err:
            raise RuntimeError(f"ffmpeg failed: {msg[-800:] or self.err}")


def frame_reader(gpu: Any, w: int, h: int, pix: str, hdr: str | None, dither: bool = True) -> Callable[[Any, int], np.ndarray]:
    """GPU target -> bytes in the pixel format the encoder wants."""
    if pix == "nv12":

        def nv12(t: Any, f: int) -> np.ndarray:
            o = gpu.core("pack_nv12", gpu.target(w // 4, h * 3 // 2, 4, "f1"), {"outSize": (float(w), float(h)), "dither": 1.0 if dither else 0.0, "frame": f}, {"tex": t})
            a = np.empty((h * 3 // 2, w), np.uint8)
            o.fbo.read_into(a, components=4, alignment=1)
            gpu.release(o)
            return a

        return nv12
    deep = pix == "rgba64le"

    def rgba(t: Any, f: int) -> np.ndarray:
        o = gpu.core("final", gpu.target(w, h, 4, "nu2" if deep else "f1"), {"straight": 1, "dither": 0.0 if deep else 1.0, "bg": (0.0, 0.0, 0.0, 0.0), "hdr": {"pq": 1, "hlg": 2}.get(hdr or "", 0), "frame": f}, {"tex": t})
        a = np.empty((h, w, 4), np.uint16 if deep else np.uint8)
        o.fbo.read_into(a, components=4, alignment=1, dtype="nu2" if deep else "f1")
        gpu.release(o)
        return a

    return rgba


def worker_main() -> None:
    """Reads one JSON job, then chunk lines from stdin; prints JSON progress lines."""
    from .compositor import Renderer
    from .gl import GPU

    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    job = json.loads(sys.stdin.readline())
    say = lambda **k: print(json.dumps(k), file=out, flush=True)  # noqa: E731
    try:
        doc = Project.model_validate_json(Path(job["doc"]).read_text())
        seq = doc.seq(job["seq"])
        audio = None
        if job.get("features"):
            from .sound import Hearing

            audio = Hearing.load(job["features"])
        gpu = GPU(pool_mb=900)
        r = Renderer(gpu, doc, audio, hdr=bool(job.get("hdr")), readers=8)
        w, h, fps = job["w"], job["h"], job["fps"]
        scale = job["scale"]
        read = frame_reader(gpu, w, h, job["pix"], job.get("hdr"))
        say(ready=True, gpu=gpu.renderer)
        for line in sys.stdin:
            c = json.loads(line)
            if c.get("stop"):
                break
            tmp = c["out"] + ".tmp" + Path(c["out"]).suffix
            enc = ChunkEncoder(tmp, w, h, fps, job["args"], job["pix"])
            t0 = time.time()
            for i in range(c["f0"], c["f1"]):
                t = r.frame(i / fps + job["t0"], scale, seq.id, transparent=job["alpha"])
                if (t.w, t.h) != (w, h):
                    t = gpu.core("copy", gpu.target(w, h), {}, {"tex": t})
                enc.write(read(t, i))
                if (i - c["f0"]) % 5 == 4:
                    say(frames=5)
            say(frames=(c["f1"] - c["f0"]) % 5)
            enc.close()
            os.replace(tmp, c["out"])
            say(done=c["i"], sec=round(time.time() - t0, 2))
        r.close()
    except UserError as e:
        say(error=str(e))
    except Exception as e:
        import traceback

        say(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])


# --------------------------------------------------------------------------- orchestration


def resolve_options(seq: Sequence, preset: str, o: dict[str, Any]) -> dict[str, Any]:
    if preset not in PRESETS:
        raise UserError(f"Unknown export preset {preset!r}", f"Presets: {', '.join(PRESETS)}")
    if PRESETS[preset]["codec"] == "landing":
        raise UserError("The landing preset writes several files and is called on its own", "export(preset='landing', sequence=..., path=<folder>, options={'max_kb': 700})")
    known = {"crf", "mbps_1080", "maxrate", "kbps", "target_mb", "scale", "width", "height", "short_side", "max_side", "fps", "fps_max", "audio_kbps", "audio_channels", "lufs", "no_audio", "alpha", "speed", "hdr", "profile", "subtitles", "metadata", "chapters", "loop", "silent_audio", "place"}
    bad = [k for k in o if k not in known]
    if bad:
        raise UserError(f"Unknown export option {', '.join(map(repr, bad))}", f"Options: {', '.join(sorted(known))}")
    p = {**PRESETS[preset], **{k: v for k, v in o.items() if v is not None}}
    if str(p.get("audio_channels", "stereo")) not in ("stereo", "2", "5.1", "6"):
        raise UserError(f"audio_channels {p['audio_channels']!r} is not supported", 'Use "stereo" or "5.1"')
    if str(p.get("audio_channels")) in ("5.1", "6") and p["ext"] in ("mp3", "webm", "gif"):
        raise UserError(f"{p['ext']} files here are stereo only", "For 5.1 use an mp4 or mov preset, or wav_51")
    W, H = seq.width, seq.height
    k = float(p.get("scale", 1.0))
    if p.get("short_side"):
        k = p["short_side"] / min(W, H)
    if p.get("max_side"):
        k = min(1.0, p["max_side"] / max(W, H))
    if p.get("height") and not p.get("width"):
        k = p["height"] / H
    if p.get("width") and not p.get("height"):
        k = p["width"] / W
    if p.get("width") and p.get("height"):
        k = max(p["width"] / W, p["height"] / H)
    p["k"] = k
    p["w"], p["h"] = (max(2, round(x * k / 2) * 2) for x in (W, H))
    if "place" in PRESETS[preset]:
        if odd := [q for q in ("width", "height", "scale", "short_side", "max_side") if q in o]:
            raise UserError(f"{preset} has a fixed size, so {', '.join(odd)} cannot be set", "options.place chooses the device: app_preview_iphone, app_preview_ipad, app_preview_mac, app_preview_vision")
        from ..core import places

        at, (p["w"], p["h"]) = places.app_preview(W, H, p["place"] or None)
        p["place"], p["k"] = at.id, max(p["w"] / W, p["h"] / H)
    elif o.get("place"):
        raise UserError("options.place belongs to the preset app_preview", "Other presets keep the shape of the sequence; op resize changes it")
    fps = float(p.get("fps") or seq.fps)
    if p.get("fps_max"):
        while fps > p["fps_max"] + 0.01:
            fps /= 2
    if p["codec"] == "gif":
        fps = 100 / max(2, round(100 / fps))  # GIF delays are whole hundredths of a second
    p["out_fps"] = fps
    return p


def export(
    doc: Project,
    seq_id: str | None,
    out: str,
    preset: str = "h264",
    options: dict[str, Any] | None = None,
    t0: float = 0.0,
    t1: float | None = None,
    progress: Callable[[float, str], None] = lambda f, m: None,
    cancelled: Callable[[], bool] = lambda: False,
    workers: int | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Render a range of a sequence to a file. Returns facts measured from the finished file."""
    started = time.time()
    seq = doc.seq(seq_id)
    end = seq.end()
    if end <= 0:
        raise UserError("The sequence is empty: nothing to export")
    t1 = end if t1 is None else min(t1, end)
    if t1 - t0 <= 0:
        raise UserError(f"Export range is empty ({t0:.2f}s to {t1:.2f}s of {end:.2f}s)")
    p = resolve_options(seq, preset, options or {})
    dest = Path(out).expanduser().resolve()
    said = ""
    if dest.suffix.lower() != "." + p["ext"] and p["codec"] not in ("png", "jpg"):  # not the name that was given, so it must be free
        named = dest.with_suffix("." + p["ext"])
        dest = written.free(named)
        said = written.moved(named, dest)
    written.keep_sources(doc, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = cache_dir("render") / f"job-{os.getpid()}-{int(time.time() * 1000)}"
    work.mkdir(parents=True)
    try:
        r = _export(doc, seq, dest, preset, p, t0, t1, progress, cancelled, workers, use_cache, work, started)
        if dest.is_file():
            written.remember(dest)
        return {**r, "warnings": [*(r.get("warnings") or []), said]} if said else r
    finally:
        for f in work.glob("*"):
            f.unlink(missing_ok=True)
        work.rmdir()


def _export(doc: Project, seq: Sequence, dest: Path, preset: str, p: dict[str, Any], t0: float, t1: float, progress: Any, cancelled: Any, workers: int | None, use_cache: bool, work: Path, started: float) -> dict[str, Any]:
    fps = p["out_fps"]
    nframes = max(1, to_frame(t1 - t0, fps))
    warnings: list[str] = []
    # ---- audio
    wav = None
    from .sound import hear, wanted

    reactive = p["codec"] != "audio" and wanted(doc, seq)
    can_sound = p["codec"] not in ("gif", "webp", "apng", "png", "jpg")
    silent = bool(p.get("silent_audio")) and can_sound and p["codec"] != "audio"  # some places refuse a file without a sound track
    need_audio = p["codec"] == "audio" or (not p.get("no_audio") and can_sound)
    lufs = None
    featfile = None
    heard = None
    if reactive:
        progress(0.01, "listening to the mix")
        heard = hear(doc, seq)  # the same call the viewer makes, so both show the same movement
        featfile = heard.save(work) if heard else None
    if need_audio:
        progress(0.01, "mixing audio")
        s2 = seq
        if p.get("lufs") is not None:
            s2 = seq.model_copy(update={"loudness": p["lufs"]})
        six = str(p.get("audio_channels", "stereo")) in ("5.1", "6")
        mix = AudioEngine(doc).mix(s2, surround=six)
        warnings += mix.warnings
        a = mix.master
        lufs = mix.lufs
        i0, i1 = int(round(t0 * 48000)), int(round(t0 * 48000)) + int(round(nframes / fps * 48000))
        cut = a[i0:i1]
        if len(cut) < i1 - i0:
            cut = np.pad(cut, ((0, i1 - i0 - len(cut)), (0, 0)))
        if need_audio and (np.any(cut) or p["codec"] == "audio"):
            wav = write_wav(work / "mix.wav", cut)
    if silent and wav is None:
        lufs = None
        wav = write_wav(work / "mix.wav", np.zeros((int(round(nframes / fps * 48000)), 6 if str(p.get("audio_channels")) in ("5.1", "6") else 2), np.float32))
        warnings.append("There is no sound, so the file has a silent stereo track")
    if cancelled():
        raise UserError("Export cancelled")
    if p["codec"] == "audio":
        kb = p.get("audio_kbps")
        args = {"wav": ["-c:a", "pcm_s24le"], "flac": ["-c:a", "flac"], "mp3": ["-c:a", "libmp3lame", "-b:a", f"{kb or 320}k"], "m4a": ["-c:a", "aac", "-b:a", f"{kb or 256}k"]}[p["ext"]]
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", "-i", str(wav), *args, str(dest)])
        progress(1.0, "done")
        return _facts(dest, started, {"lufs": lufs, "warnings": warnings})
    # ---- picture
    from .html import prepare

    prepare(doc, seq, lambda f, m: progress(0.02, m))
    alpha = bool(p.get("alpha"))
    still_seq = p["codec"] in ("png", "jpg")
    lossless = p["codec"] in ("gif", "webp", "apng") or still_seq or bool(p.get("target_mb"))
    w, h = p["w"], p["h"]
    if p.get("target_mb"):
        secs = nframes / fps
        p["kbps"] = max(80.0, p["target_mb"] * 8000 / secs - (p.get("audio_kbps", 128) if wav else 0)) * 0.97
    hdr = p.get("hdr")
    if lossless:
        args = ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgra" if alpha else "bgr0"]
        ext = "mkv"
    else:
        args = video_args(p, w, h, fps)
        ext = {"vp9": "webm", "prores": "mov", "dnxhr": "mov"}.get(p["codec"], "mp4")
    ten = hdr or p["codec"] in ("hevc", "hevc_hw", "av1", "prores") or (p["codec"] == "dnxhr")
    pix = "rgba64le" if ten else "nv12" if not alpha and not lossless and w % 4 == 0 and p["codec"] in ("h264", "h264_hw") else "rgba"
    size = max(1, round(fps * (4 if nframes > fps * 40 else 2)))
    chunks = [(i, a, min(nframes, a + size)) for i, a in enumerate(range(0, nframes, size))]
    cdir = cache_dir("chunks")
    fkey = heard.envelopes_key() if heard else ""
    files: list[Path] = []
    todo: list[tuple[int, int, int]] = []
    for i, a, b in chunks:
        seen = heard.key(doc, seq, t0 + a / fps, t0 + b / fps) if heard else ""
        fp = fingerprint(doc, seq, t0 + a / fps, t0 + b / fps, [args, w, h, fps, pix, alpha, hdr, a if t0 else a, *([seen] if seen else [])], fkey)
        f = cdir / f"{fp}.{ext}"
        files.append(f)
        if use_cache and f.exists():
            os.utime(f)
        else:
            todo.append((i, a, b))
    n_cached = len(chunks) - len(todo)
    total = sum(b - a for _, a, b in todo) or 1
    done_frames = 0
    lock = threading.Lock()
    if todo:
        docfile = work / "doc.json"
        docfile.write_text(doc.model_dump_json())
        job = {"doc": str(docfile), "seq": seq.id, "w": w, "h": h, "fps": fps, "scale": p["k"], "args": args, "pix": pix, "alpha": alpha, "hdr": hdr, "features": featfile, "t0": t0}
        nw = min(workers_for(workers), len(todo))
        pending: queue.Queue[tuple[int, int, int]] = queue.Queue()
        for c in todo:
            pending.put(c)
        errors: list[str] = []
        procs: list[subprocess.Popen[str]] = []

        def drive() -> None:
            nonlocal done_frames
            pr = subprocess.Popen([sys.executable, "-m", "framewright.render.worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            procs.append(pr)
            assert pr.stdin and pr.stdout
            try:
                pr.stdin.write(json.dumps(job) + "\n")
                pr.stdin.flush()

                def feed() -> bool:
                    try:
                        i, a, b = pending.get_nowait()
                    except queue.Empty:
                        pr.stdin.write('{"stop": true}\n')  # type: ignore[union-attr]
                        pr.stdin.flush()  # type: ignore[union-attr]
                        return False
                    pr.stdin.write(json.dumps({"i": i, "f0": a, "f1": b, "out": str(files[i])}) + "\n")  # type: ignore[union-attr]
                    pr.stdin.flush()  # type: ignore[union-attr]
                    return True

                for line in pr.stdout:
                    m = json.loads(line)
                    if "error" in m:
                        errors.append(m["error"] + ("\n" + m["trace"] if m.get("trace") else ""))
                        break
                    if m.get("ready") or "done" in m:
                        if errors or cancelled():
                            break
                        feed()
                    elif m.get("frames"):
                        with lock:
                            done_frames += m["frames"]
                            el = time.time() - t_start
                            rate = done_frames / max(0.1, el)
                            left = (total - done_frames) / max(0.1, rate)
                            progress(0.03 + 0.9 * done_frames / total, f"rendering {done_frames}/{total} frames, {rate:.0f} fps, {left:.0f}s left")
                    if cancelled():
                        break
            except (BrokenPipeError, OSError) as e:
                errors.append(f"render worker died: {e}")
            finally:
                if pr.poll() is None and (errors or cancelled()):
                    pr.kill()
                pr.wait()
                if pr.returncode not in (0, -9) and not errors:
                    errors.append(f"render worker exited with code {pr.returncode}")

        t_start = time.time()
        ths = [threading.Thread(target=drive, daemon=True) for _ in range(nw)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        if cancelled():
            raise UserError("Export cancelled")
        if errors:
            raise UserError(f"Render failed: {errors[0]}")
        lost = [str(i) for i, _, _ in todo if not files[i].exists()]
        if lost:
            raise UserError(f"Render failed: chunks {', '.join(lost)} are missing")
    progress(0.94, "joining")
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{f}'\n" for f in files))
    joined = ["-f", "concat", "-safe", "0", "-i", str(lst)]
    meta = [q for k, v in (p.get("metadata") or {}).items() for q in ("-metadata", f"{k}={v}")]
    chap: list[str] = []
    if p.get("chapters", True) and any(m.kind == "chapter" for m in seq.markers) and p["ext"] in ("mp4", "mov"):
        chap = ["-f", "ffmetadata", "-i", str(_chapters(seq, work, t0, t1))]
    if still_seq:
        folder = dest if not dest.suffix else dest.with_suffix("")
        folder.mkdir(parents=True, exist_ok=True)
        q = ["-q:v", "2"] if p["codec"] == "jpg" else []
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, *q, "-start_number", "0", str(folder / f"%05d.{p['ext']}")])
        progress(1.0, "done")
        return {"path": str(folder), "frames": nframes, "seconds_taken": round(time.time() - started, 1), "warnings": warnings}
    if p["codec"] == "gif":
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, "-filter_complex", "[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", str(int(p.get("loop", 0))), str(dest)])
    elif p["codec"] == "webp":
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, "-c:v", "libwebp_anim", "-quality", "80", "-loop", str(int(p.get("loop", 0))), str(dest)])
    elif p["codec"] == "apng":
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, "-f", "apng", "-plays", str(int(p.get("loop", 0))), str(dest)])
    elif p.get("target_mb"):
        va = video_args(p, w, h, fps)
        au = ["-c:a", "aac", "-b:a", f"{p.get('audio_kbps', 128)}k"] if wav else ["-an"]
        log = str(work / "2pass")
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, *va, "-pass", "1", "-passlogfile", log, "-an", "-f", "null", "-"])
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, *(["-i", wav] if wav else []), "-map", "0:v", *(["-map", "1:a"] if wav else []), *va, "-pass", "2", "-passlogfile", log, *au, "-movflags", "+faststart", *meta, str(dest)])
    else:
        ac = {"webm": ["-c:a", "libopus", "-b:a", f"{p.get('audio_kbps', 160)}k"], "mov": ["-c:a", "pcm_s24le"], "mxf": ["-c:a", "pcm_s24le"]}.get(p["ext"], ["-c:a", "aac", "-b:a", f"{p.get('audio_kbps', 256)}k", "-ar", "48000"])
        mov = ["-movflags", "+faststart"] if p["ext"] in ("mp4", "mov") else []
        subs = _subs(doc, seq, p, work, t0, t1, 2 if wav else 1)
        if chap:
            meta = ["-map_chapters", str(1 + bool(wav) + len(subs[0]) // 2), *meta]
        # webm chunks carry their own alpha; copying keeps it
        _run([ffmpeg(), "-y", "-v", "error", "-nostdin", *joined, *(["-i", wav] if wav else []), *subs[0], *chap, "-map", "0:v", *(["-map", "1:a"] if wav else []), *subs[1], "-c:v", "copy", *(["-tag:v", "hvc1"] if "hevc" in p["codec"] else []), *(ac if wav else []), *mov, *meta, str(dest)])
    prune_chunks()
    progress(1.0, "done")
    if p.get("place"):
        from ..core import places

        to = places.PLACES[p["place"]]
        warnings += [f"The file {what}: {fix}" for _, what, fix in places.video_faults(to, w, h, nframes / fps, fps, mb=dest.stat().st_size / 1e6)]
    return _facts(dest, started, {"lufs": round(lufs, 1) if lufs is not None and wav else None, "frames_rendered": sum(b - a for _, a, b in todo), "chunks_reused": f"{n_cached}/{len(chunks)}", "expected_duration": round(nframes / fps, 3), "warnings": warnings, "preset": preset, "place": p.get("place") or None})


def export_stems(doc: Project, seq: Sequence, folder: Path, base: str, by: str = "bus", lufs: float | None = None) -> dict[str, Any]:
    """One WAV per bus or per track, all as long as the timeline and at the level they have in the mix, so together they are the mix
    (before master effects and the limiter)."""
    s2 = seq.model_copy(update={"loudness": lufs}) if lufs is not None else seq
    m = AudioEngine(doc).mix(s2, stems=True)
    parts = m.buses if by == "bus" else {f"{t.id} {t.name}".strip(): m.stems[t.id] for t in seq.tracks if t.id in m.stems}
    names = {"main": "other", "dialogue": "dialogue"}
    k = np.float32(10 ** (m.gain_db / 20))
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, x in parts.items():
        if not np.any(x):
            continue
        y = x * k
        peak = float(np.abs(y).max())
        f = folder / f"{base}-{re.sub(r'[^A-Za-z0-9_-]+', '-', names.get(name, name)).strip('-').lower()}.wav"
        write_wav(f, y, subtype="FLOAT")
        out.append({"stem": names.get(name, name), "path": str(f), "peak_db": round(20 * np.log10(peak + 1e-9), 1)})
    if not out:
        raise UserError("There is no sound to split into stems")
    return {"stems": out, "duration": round(len(m.master) / 48000, 3), "format": "48 kHz, 32-bit float", "note": "Same length and start for all; add them up to get the mix before master effects and limiting. Peaks above 0 dB are kept whole in float; the limiter of the finished mix catches them."}


def _subs(doc: Project, seq: Sequence, p: dict[str, Any], work: Path, t0: float, t1: float, index: int) -> tuple[list[str], list[str]]:
    """Soft subtitles: one track per language that is captioned."""
    if not p.get("subtitles") or p["ext"] not in ("mp4", "mov"):
        return [], []
    from ..interchange.subtitles import languages, sequence_cues, to_srt

    ins: list[str] = []
    maps: list[str] = []
    for i, lang in enumerate(languages(doc, seq)):
        cues = [(a - t0, b - t0, t, s) for a, b, t, s in sequence_cues(doc, seq, lang) if b > t0 and a < t1]
        f = work / f"subs{i}.srt"
        f.write_text(to_srt(cues))
        ins += ["-i", str(f)]
        maps += ["-map", f"{index + i}:s", f"-metadata:s:s:{i}", f"language={ISO3.get(lang, lang)}"]
    return ins, [*maps, "-c:s", "mov_text"]


ISO3 = {"en": "eng", "ro": "ron", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "pt": "por", "nl": "nld", "pl": "pol", "hu": "hun", "ru": "rus", "uk": "ukr", "tr": "tur", "el": "ell", "sv": "swe", "cs": "ces", "ja": "jpn", "ko": "kor", "zh": "zho", "ar": "ara", "hi": "hin"}


def _chapters(seq: Sequence, work: Path, t0: float, t1: float) -> Path:
    ms = sorted((m for m in seq.markers if m.kind == "chapter" and t0 <= m.t < t1), key=lambda m: m.t)
    lines = [";FFMETADATA1"]
    for i, m in enumerate(ms):
        e = ms[i + 1].t if i + 1 < len(ms) else t1
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int((m.t - t0) * 1000)}", f"END={int((e - t0) * 1000)}", f"title={m.name}"]
    f = work / "chapters.txt"
    f.write_text("\n".join(lines))
    return f


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise UserError(f"ffmpeg failed: {r.stderr.strip()[-800:]}")


def _facts(dest: Path, started: float, extra: dict[str, Any]) -> dict[str, Any]:
    """Probe what was really written, so success is measured and not assumed."""
    from ..media.probe import ffprobe_json

    d = ffprobe_json(str(dest))
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    dur = float(d["format"].get("duration") or 0)
    out: dict[str, Any] = {"path": str(dest), "size_mb": round(dest.stat().st_size / 1e6, 2), "duration": round(dur, 3)}
    if v:
        from fractions import Fraction

        out |= {"video": f"{v['codec_name']} {v['width']}x{v['height']} {float(Fraction(v['avg_frame_rate'])) if v['avg_frame_rate'] != '0/0' else 0:.3g}fps {v.get('pix_fmt')}"}
    if a:
        out |= {"audio": f"{a['codec_name']} {a['sample_rate']}Hz {a['channels']}ch"}
    exp = extra.pop("expected_duration", None)
    if exp and abs(dur - exp) > 0.12:
        extra["warnings"] = [*extra.get("warnings", []), f"file is {dur:.2f}s, timeline is {exp:.2f}s"]
    out |= {k: v2 for k, v2 in extra.items() if v2 not in (None, [])}
    out["seconds_taken"] = round(time.time() - started, 1)
    return out


def picture_differs(path: str, times: list[float], want: Callable[[list[float], int], list[np.ndarray]], width: int = 160) -> list[dict[str, float]]:
    """Compare frames of a finished file with the timeline. Returns the moments that do not match, with their mean difference (0..255)."""
    import cv2

    from ..media.decode import VideoReader

    ref = want(times, width * 2)
    rd = VideoReader(path)
    bad = []
    try:
        for t, b in zip(times, ref):
            h = max(2, round(width * b.shape[0] / b.shape[1]))
            a = rd.frame(t).to_ndarray(format="rgba")
            pair = []
            for q in (a, b):
                f = q.astype(np.float32)
                f = f[..., :3] * (f[..., 3:4] / 255)
                pair.append(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA))
            d = float(np.abs(pair[0] - pair[1]).mean())
            if d > 14:
                bad.append({"at": round(t, 2), "difference": round(d, 1)})
    finally:
        rd.close()
    return bad


def prune_chunks(limit_gb: float | None = None) -> None:
    lim = (limit_gb or float(os.environ.get("FRAMEWRIGHT_CACHE_GB", "12"))) * 1e9
    fs = sorted(cache_dir("chunks").glob("*"), key=lambda f: f.stat().st_mtime)
    total = sum(f.stat().st_size for f in fs)
    for f in fs:
        if total <= lim:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)


