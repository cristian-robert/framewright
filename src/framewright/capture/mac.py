"""Records this Mac's screen, camera and microphone for a number of seconds. On the screen the mouse is watched too, so clicks are in the log."""

from __future__ import annotations

import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.paths import ffmpeg
from .log import Film, Point
from .timeline import Clock, encode, grid, replay, video_times

PANES = {"screen": "Screen & System Audio Recording", "camera": "Camera", "microphone": "Microphone"}
# asking happens in a process of its own: macOS ends a program that asks without having a reason text
ASK = """import sys, threading, objc
g = {}; objc.loadBundle("AVFoundation", g, "/System/Library/Frameworks/AVFoundation.framework", scan_classes=False)
objc.registerMetaDataForSelector(b"AVCaptureDevice", b"requestAccessForMediaType:completionHandler:", {"arguments": {3: {"callable": {"retval": {"type": b"v"}, "arguments": {0: {"type": b"^v"}, 1: {"type": b"Z"}}}}}})
done, said = threading.Event(), []
objc.lookUpClass("AVCaptureDevice").requestAccessForMediaType_completionHandler_(sys.argv[1], lambda ok: (said.append(bool(ok)), done.set()))
done.wait(90); sys.exit(0 if said and said[0] else 3)"""


def _host() -> str:
    """The app macOS holds responsible for us, whose name is in the privacy settings: the terminal or Claude."""
    try:
        pid = ctypes.CDLL(None).responsibility_get_pid_responsible_for_pid(os.getpid())
        path = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout.strip()
    except (AttributeError, OSError, subprocess.CalledProcessError):
        path = ""
    m = re.search(r"([^/]+)\.app/", path)
    return m.group(1) if m else "the app you started Framewright from"


def permission(what: str) -> str:
    """granted, denied or unknown (macOS has not asked yet), without asking."""
    if what == "screen":
        import Quartz

        return "granted" if Quartz.CGPreflightScreenCaptureAccess() else "denied"
    import objc

    objc.loadBundle("AVFoundation", {}, "/System/Library/Frameworks/AVFoundation.framework", scan_classes=False)
    n = objc.lookUpClass("AVCaptureDevice").authorizationStatusForMediaType_({"camera": "vide", "microphone": "soun"}[what])
    return {0: "unknown", 3: "granted"}.get(n, "denied")


def allow(what: str, tell: Callable[[float, str], None]) -> None:
    """Go on only with permission. macOS asks the person once; after a no, only they can change it."""
    now = permission(what)
    if now == "unknown":
        tell(0.0, f"waiting for the person to allow the {what} in the macOS dialog")
        code = subprocess.run([sys.executable, "-c", ASK, {"camera": "vide", "microphone": "soun"}[what]], capture_output=True, timeout=120, check=False).returncode
        now = "granted" if code == 0 else "denied"
    if now != "granted":
        raise UserError(
            f"macOS does not let {_host()} use the {what}" if what != "screen" else f"macOS does not let {_host()} record the screen",
            f"The person has to allow it: System Settings > Privacy & Security > {PANES[what]} > switch on {_host()}. Then quit and reopen that app, run `framewright stop`, and record again. Framewright cannot and does not change this setting.",
        )


def devices() -> dict[str, list[str]]:
    """Cameras, screens and microphones as ffmpeg numbers them."""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""], capture_output=True, text=True, check=False)
    out: dict[str, list[str]] = {"video": [], "audio": []}
    kind = "video"
    for line in r.stderr.splitlines():
        if "audio devices" in line:
            kind = "audio"
        elif m := re.search(r"\] \[\d+\] (.+?)(?:\s+\[uid:.*)?$", line):
            out[kind].append(m.group(1))
    return out


def _usual(kind: str) -> str:
    """The camera or microphone the person has chosen in macOS."""
    import objc

    objc.loadBundle("AVFoundation", {}, "/System/Library/Frameworks/AVFoundation.framework", scan_classes=False)
    d = objc.lookUpClass("AVCaptureDevice").defaultDeviceWithMediaType_({"camera": "vide", "microphone": "soun"}[kind])
    return str(d.localizedName()) if d is not None else ""


def _choose(names: list[str], want: str | bool | None, kind: str) -> int:
    if isinstance(want, str):
        hit = [i for i, n in enumerate(names) if want.casefold() in n.casefold()]
        if not hit:
            raise UserError(f"No {kind} {want!r}", f"There are: {', '.join(names) or 'none'}")
        return hit[0]
    usual = _usual(kind)
    if usual in names:
        return names.index(usual)
    usable = [i for i, n in enumerate(names) if not re.search(r"BlackHole|Teams|Loopback|Desk View|Capture screen", n)]
    if not usable:
        raise UserError(f"This Mac has no {kind}", f"Connect one. macOS lists: {', '.join(names) or 'none'}")
    return usable[0]


@dataclass
class _Mouse:
    """Where the pointer is and when it is pressed, read 120 times a second. macOS needs no permission for that."""

    bounds: tuple[float, float, float, float]
    path: list[tuple[float, float, float]] = field(default_factory=list)
    presses: list[tuple[float, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._off = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        import Quartz

        x0, y0, w, h = self.bounds
        down = True  # a button that is already held is not a click of this recording
        while not self._off.wait(1 / 120):
            t = time.clock_gettime(time.CLOCK_UPTIME_RAW)
            p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            now = any(Quartz.CGEventSourceButtonState(Quartz.kCGEventSourceStateCombinedSessionState, b) for b in (Quartz.kCGMouseButtonLeft, Quartz.kCGMouseButtonRight))
            x, y = (p.x - x0) / w, (p.y - y0) / h
            self.path.append((t, x, y))
            if now and not down and 0 <= x <= 1 and 0 <= y <= 1:
                self.presses.append((t, x, y))
            down = now

    def stop(self) -> None:
        self._off.set()
        self._th.join()


def screens() -> list[tuple[float, float, float, float]]:
    """(x, y, width, height) of every display in points, the main one first."""
    import Quartz

    _, ids, _ = Quartz.CGGetActiveDisplayList(16, None, None)
    out = []
    for d in ids or ():
        b = Quartz.CGDisplayBounds(d)
        out.append((b.origin.x, b.origin.y, b.size.width, b.size.height))
    return out


def _run(source: list[str], raw: Path, seconds: float, coder: list[str], tell: Callable[[float, str], None], cancelled: Callable[[], bool], say: str) -> float:
    """Record with ffmpeg; returns the moment the file's time zero stands for, on the clock of the Mac's uptime."""
    p = subprocess.Popen([ffmpeg(), "-y", "-hide_banner", "-nostats", *source, "-t", f"{seconds:g}", *coder, str(raw)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    said: list[str] = []
    assert p.stderr
    err = p.stderr

    def read() -> None:
        said.extend(err)

    th = threading.Thread(target=read, daemon=True)
    th.start()
    t0 = time.time()
    while p.poll() is None:
        gone = time.time() - t0
        if cancelled():
            p.send_signal(signal.SIGINT)
            p.wait(10)
            raw.unlink(missing_ok=True)
            from ..ai.registry import Cancelled

            raise Cancelled
        if gone > seconds + 30:
            p.kill()
            raise UserError(f"The {say} gave no pictures or sound", "Another program may be using it")
        tell(min(0.7, 0.7 * gone / seconds), f"recording the {say}, {max(0.0, seconds - gone):.0f} s left")
        time.sleep(0.1)
    th.join(5)
    text = "".join(said)
    if p.returncode or not raw.exists():
        raise UserError(f"The {say} could not be recorded: {' '.join(q.strip() for q in said[-4:])[-400:]}", "Close programs that may be using it and try again")
    starts = [float(q) for q in re.findall(r"Duration: .*?start: ([\d.]+)", text)]
    return starts[0] if starts else 0.0


class _Rec:
    """One ffmpeg that records until it is told to stop. zero: the moment the file's time zero stands for, on the clock of the Mac's uptime."""

    def __init__(self, source: list[str], raw: Path, coder: list[str], say: str):
        self.raw, self.say, self.zero = raw, say, 0.0
        self.said: list[str] = []
        self._begun = threading.Event()
        self.p = subprocess.Popen([ffmpeg(), "-y", "-hide_banner", "-nostats", *source, *coder, str(raw)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self._th = threading.Thread(target=self._read, daemon=True)
        self._th.start()

    def _read(self) -> None:
        assert self.p.stderr
        for line in self.p.stderr:
            self.said.append(line)
            if (m := re.search(r"Duration: .*?start: ([\d.]+)", line)) and not self.zero:
                self.zero = float(m.group(1))
                self._begun.set()
        self._begun.set()

    def begun(self) -> bool:
        if self.p.poll() is not None:
            raise UserError(f"The {self.say} could not be recorded: {' '.join(q.strip() for q in self.said[-4:])[-400:]}", "Close programs that may be using it and try again")
        return self._begun.is_set() and self.zero > 0

    def stop(self) -> None:
        if self.p.poll() is None and self.p.stdin:
            try:
                self.p.stdin.write("q")  # ffmpeg finishes the file
                self.p.stdin.close()
                self.p.wait(20)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait(5)
        self._th.join(5)


def together(recs: list[_Rec], seconds: float, tell: Callable[[float, str], None], cancelled: Callable[[], bool]) -> list[float]:
    """Let several recorders run until all of them hold the same seconds. Returns where that stretch begins in each file."""
    t0, end = time.time(), 0.0
    try:
        while True:
            if cancelled():
                from ..ai.registry import Cancelled

                raise Cancelled
            now = time.clock_gettime(time.CLOCK_UPTIME_RAW)
            begun = [r.begun() for r in recs]  # each is asked, so that one that has died is noticed
            if all(begun):
                end = max(r.zero for r in recs) + seconds
                if now >= end + 0.25:
                    break
                tell(min(0.6, 0.6 * (1 - (end - now) / seconds)), f"recording, {max(0.0, end - now):.0f} s left")
            elif time.time() - t0 > 30:
                late = next(r for r in recs if not r.zero)
                raise UserError(f"The {late.say} gave no pictures or sound", "Another program may be using it")
            time.sleep(0.05)
    finally:
        for r in recs:
            r.stop()
    first = max(r.zero for r in recs)
    return [first - r.zero for r in recs]


def record_both(out: Path, beside: Path, seconds: float, tell: Callable[[float, str], None], cancelled: Callable[[], bool], display: int = 1, region: list[float] | None = None, microphone: str | bool | None = True, fps: float = 60.0, show_pointer: bool = False, camera: str | bool = True, camera_fps: float = 30.0, camera_size: str = "1920x1080") -> tuple[Film, Film]:
    """The screen into one file, the camera with the microphone into another; both begin at the same moment."""
    for q in ("screen", "camera", *(["microphone"] if microphone else [])):
        allow(q, tell)
    have, all_ = devices(), screens()
    n, (x, y, w, h), crop = _part(have, all_, display, region)
    cams = [q if not q.startswith("Capture screen") else "" for q in have["video"]]
    cam = _choose(cams, camera if isinstance(camera, str) else None, "camera")
    mic = _choose(have["audio"], microphone, "microphone") if microphone else None
    a, b = out.with_suffix(".raw.mov"), beside.with_suffix(".raw.mov")
    coder = ["-fps_mode", "passthrough", "-enc_time_base", "1:60000", "-c:v", "h264_videotoolbox", "-q:v", "85", "-color_range", "tv", "-c:a", "pcm_s16le"]
    mouse = _Mouse(all_[display - 1])
    try:
        recs = [_Rec(["-f", "avfoundation", "-framerate", f"{fps:g}", "-capture_cursor", str(int(show_pointer)), "-pixel_format", "nv12", "-i", f"{n}:none"], a, [*crop, *coder], "screen")]
        try:
            recs.append(_Rec(["-f", "avfoundation", "-framerate", f"{camera_fps:g}", "-video_size", camera_size, "-i", f"{cam}:{'none' if mic is None else mic}"], b, ["-pix_fmt", "yuv420p", *coder], "camera"))
            at = together(recs, seconds, tell, cancelled)
        finally:
            for r in recs:
                r.stop()
        mouse.stop()
        size, length = _even(a, out, fps, seconds, False, lambda f, m: tell(0.6 + 0.2 * f, m), at[0])
        seen, long = _even(b, beside, camera_fps, seconds, mic is not None, lambda f, m: tell(0.8 + 0.2 * f, m), at[1])
    finally:
        mouse.stop()
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)
    zero = max(r.zero for r in recs)
    log, pointer = _moves(mouse, zero, length, (x, y, w, h), size)
    screen = Film(log, length, size, [] if show_pointer else pointer, ["The pointer is in the picture as macOS drew it"] if show_pointer else [])
    return screen, Film({}, long, seen, [], [f"Recorded with {cams[cam]}" + (f" and {have['audio'][mic]}" if mic is not None else ", without sound")])


def _part(have: dict[str, list[str]], all_: list[tuple[float, float, float, float]], display: int, region: list[float] | None) -> tuple[int, tuple[float, float, float, float], list[str]]:
    """Which device a display is for ffmpeg, the part of it that is wanted, and how to cut it out."""
    if not 1 <= display <= len(all_):
        raise UserError(f"There is no display {display}", f"This Mac has {len(all_)}")
    if region and not (len(region) == 4 and all(0 <= q <= 1 for q in region) and region[2] > 0.02 and region[3] > 0.02 and region[0] + region[2] <= 1.001 and region[1] + region[3] <= 1.001):
        raise UserError(f"region is [x, y, width, height] in 0..1 of the screen, got {region}")
    names = [i for i, n in enumerate(have["video"]) if n.startswith("Capture screen")]
    if len(names) < display:
        raise UserError("macOS offers no screen to record", f"It lists: {', '.join(have['video']) or 'nothing'}")
    x, y, w, h = region or (0.0, 0.0, 1.0, 1.0)
    return names[display - 1], (x, y, w, h), ["-vf", f"crop=trunc(iw*{w}/2)*2:trunc(ih*{h}/2)*2:iw*{x}:ih*{y}"] if region else []


def record_screen(out: Path, seconds: float, tell: Callable[[float, str], None], cancelled: Callable[[], bool], display: int = 1, region: list[float] | None = None, microphone: str | bool | None = None, fps: float = 60.0, show_pointer: bool = False) -> Film:
    """The screen, or a part of it: region = [x, y, width, height] in 0..1. The pointer is left out of the picture and kept as a track."""
    allow("screen", tell)
    if microphone:
        allow("microphone", tell)
    have, all_ = devices(), screens()
    n, part, crop = _part(have, all_, display, region)
    mic = _choose(have["audio"], microphone, "microphone") if microphone else None
    raw = out.with_suffix(".raw.mov")
    mouse = _Mouse(all_[display - 1])
    try:
        zero = _run(["-f", "avfoundation", "-framerate", f"{fps:g}", "-capture_cursor", str(int(show_pointer)), "-pixel_format", "nv12", "-i", f"{n}:{'none' if mic is None else mic}"], raw, seconds + 0.1,
                    ["-fps_mode", "passthrough", "-enc_time_base", "1:60000", *crop, "-c:v", "h264_videotoolbox", "-q:v", "85", "-color_range", "tv", "-c:a", "pcm_s16le"], tell, cancelled, "screen")  # fmt: skip
        mouse.stop()
        size, length = _even(raw, out, fps, seconds, mic is not None, tell)
    finally:
        mouse.stop()
        raw.unlink(missing_ok=True)

    log, pointer = _moves(mouse, zero, length, part, size)
    return Film(log, length, size, [] if show_pointer else pointer, ["The pointer is in the picture as macOS drew it"] if show_pointer else [])


def _moves(mouse: _Mouse, zero: float, length: float, part: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[dict[str, Any], list[Point]]:
    """The log of a screen recording and the way of the pointer. zero: when the film begins, on the clock of the Mac's uptime."""
    x, y, w, h = part

    def inside(px: float, py: float) -> tuple[float, float]:
        return (px - x) / w, (py - y) / h

    pointer: list[Point] = []
    for t, px, py in mouse.path:
        at, (qx, qy) = t - zero, inside(px, py)
        if 0 <= at <= length and (not pointer or at > pointer[-1][0]):
            pointer.append((at, qx, qy))
    clicks = [{"t": round(t - zero, 3), "x": round(qx, 4), "y": round(qy, 4)} for t, px, py in mouse.presses for qx, qy in [inside(px, py)] if 0 <= t - zero <= length and 0 <= qx <= 1 and 0 <= qy <= 1]
    return {"pointer": "mouse", "size": list(size), "clicks": clicks, "actions": [{"t": c["t"], "end": c["t"], "do": "tap", "label": ""} for c in clicks]}, _thin(pointer)


def _thin(path: list[Point]) -> list[Point]:
    """Drop the points between two equal neighbours: a resting pointer needs only its first and last moment."""
    return [p for i, p in enumerate(path) if i in (0, len(path) - 1) or p[1:] != path[i - 1][1:] or p[1:] != path[i + 1][1:]]


def _even(raw: Path, out: Path, fps: float, seconds: float, sound: bool, tell: Callable[[float, str], None], begin: float = 0.0) -> tuple[tuple[int, int], float]:
    """The raw recording from begin on an even grid, with its sound."""
    from ..media.probe import probe

    a = probe(raw)
    times = video_times(raw)
    if not times:
        raise UserError("The recording has no picture", "Try again")
    size = (a.width // 2 * 2, a.height // 2 * 2)
    clock = Clock(fps)
    clock.roll(begin)
    clock.cut(begin + seconds)
    picks = grid(times, clock)
    encode(replay(raw, picks), len(picks), fps, size, out, ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", f"{a.width}x{a.height}"], tell=lambda f: tell(0.7 + 0.28 * f, "writing the video"))
    if sound:
        both = out.with_suffix(".sound.mp4")
        r = subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(out), "-i", str(raw), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", f"aresample=48000:async=1:first_pts=0,atrim=start={begin:.5f},asetpts=PTS-STARTPTS,apad,atrim=0:{len(picks) / fps:.4f}", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(both)], capture_output=True, text=True, check=False)
        if r.returncode:
            both.unlink(missing_ok=True)
            raise UserError(f"The sound could not be added: {r.stderr[-300:]}")
        both.replace(out)
    return size, len(picks) / fps


def record_camera(out: Path, seconds: float, tell: Callable[[float, str], None], cancelled: Callable[[], bool], camera: str | None = None, microphone: str | bool | None = True, fps: float = 30.0, size: str = "1920x1080") -> Film:
    """The camera with the microphone."""
    allow("camera", tell)
    if microphone:
        allow("microphone", tell)
    have = devices()
    cams = [n if not n.startswith("Capture screen") else "" for n in have["video"]]
    cam = _choose(cams, camera, "camera")
    mic = _choose(have["audio"], microphone, "microphone") if microphone else None
    raw = out.with_suffix(".raw.mov")
    try:
        _run(["-f", "avfoundation", "-framerate", f"{fps:g}", "-video_size", size, "-i", f"{cam}:{'none' if mic is None else mic}"], raw, seconds + 0.1,
             ["-fps_mode", "passthrough", "-enc_time_base", "1:60000", "-c:v", "h264_videotoolbox", "-q:v", "85", "-pix_fmt", "yuv420p", "-color_range", "tv", "-c:a", "pcm_s16le"], tell, cancelled, "camera")  # fmt: skip
        got, length = _even(raw, out, fps, seconds, mic is not None, tell)
    finally:
        raw.unlink(missing_ok=True)
    return Film({}, length, got, [], [f"Recorded with {cams[cam]}" + (f" and {have['audio'][mic]}" if mic is not None else ", without sound")])


def record_voice(out: Path, seconds: float, tell: Callable[[float, str], None], cancelled: Callable[[], bool], microphone: str | bool | None = None) -> Film:
    """The microphone as a 48 kHz WAV."""
    allow("microphone", tell)
    names = devices()["audio"]
    mic = _choose(names, microphone, "microphone")
    _run(["-f", "avfoundation", "-i", f"none:{mic}"], out, seconds, ["-c:a", "pcm_s24le", "-ar", "48000"], tell, cancelled, "microphone")
    from ..media.probe import probe

    a = probe(out)
    notes = [f"Recorded with {names[mic]}"]
    peak = _peak(out)
    if peak < -60:
        lid = "The Mac's lid is closed, which switches its own microphone off. " if names[mic].startswith("MacBook") and _lid_closed() else ""
        notes.append(f"The recording is almost silent (peak {peak:.0f} dB). {lid}options.microphone chooses another: {', '.join(names)}")
    return Film({}, a.duration, (0, 0), [], notes)


def _lid_closed() -> bool:
    r = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"], capture_output=True, text=True, check=False)
    return '"AppleClamshellState" = Yes' in r.stdout


def _peak(path: Path) -> float:
    import numpy as np
    import soundfile as sf

    x, _ = sf.read(str(path), dtype="float32")
    return float(20 * np.log10(np.abs(x).max(initial=0) + 1e-9))


def as_info() -> dict[str, Any]:
    """What could be recorded, and what macOS allows."""
    have = devices()
    return {
        "permission": {k: permission(k) for k in PANES}, "app": _host(), "cameras": [n for n in have["video"] if not n.startswith("Capture screen")], "microphones": have["audio"], "screens": [f"{w:.0f}x{h:.0f}" for _, _, w, h in screens()],
    }  # fmt: skip
