"""Records an Android phone or emulator through adb, on its own or while a Maestro flow runs in it."""

from __future__ import annotations

import bisect
import contextlib
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from . import secrets
from .log import Film, leave

LONGEST = 180  # seconds; what screenrecord allows on most versions of Android
STAMPS = (b"#VV1NSC0PET1ME2#", b"#VV1NSC0PET1ME!#")  # screenrecord writes the moment of every picture into the file, for Android's own tool Winscope
UNTRIED = "Recording Android has not been tried on a real phone or emulator yet: compare the film, the taps and the settings of the device with what you expect"
STATUS_BAR = [
    "enter", "clock -e hhmm 0941", "notifications -e visible false", "network -e airplane hide", "network -e wifi show -e level 4 -e fully true", "network -e mobile show -e datatype none -e level 4 -e fully true", "battery -e level 100 -e plugged false",
    "status -e volume hide -e bluetooth hide -e location hide -e alarm hide -e sync hide -e mute hide -e speakerphone hide",
]  # fmt: skip


def adb() -> str:
    homes = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT"), "~/Library/Android/sdk"]
    for f in (*(Path(h).expanduser() / "platform-tools" / "adb" for h in homes if h), Path("/opt/homebrew/bin/adb")):
        if f.is_file():
            return str(f)
    if found := shutil.which("adb"):
        return found
    raise UserError("adb is not installed, so no Android device can be reached", "Install Android Studio, or: brew install --cask android-platform-tools")


def _adb(*args: str, timeout: float = 30) -> bytes:
    try:
        r = subprocess.run([adb(), *args], capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise UserError(f"The Android device did not answer within {timeout:.0f} s", "Is it on, unlocked and connected?") from None
    if r.returncode:
        raise UserError(f"adb failed: {(r.stderr or r.stdout).decode(errors='replace').strip()[-300:]}")
    return r.stdout


def shell(serial: str, command: str, timeout: float = 30) -> str:
    return _adb("-s", serial, "shell", command, timeout=timeout).decode(errors="replace").replace("\r\n", "\n").strip()


def pick(device: str | None) -> tuple[str, str]:
    """(serial, name) of the device that was asked for; without a name, the only one that is connected. None is ever started."""
    on, other = [], []
    for line in _adb("devices", "-l").decode(errors="replace").splitlines()[1:]:
        q = line.split()
        if len(q) < 2:
            continue
        if q[1] != "device":
            other.append(f"{q[0]} ({q[1]})")
            continue
        name = next((v[6:] for v in q if v.startswith("model:")), q[0])
        if q[0].startswith("emulator-"):
            with contextlib.suppress(UserError):
                name = _adb("-s", q[0], "emu", "avd", "name").decode(errors="replace").splitlines()[0].strip() or name
        on.append((q[0], name))
    if device:
        hit = [d for d in on if device in d]
        if not hit:
            raise UserError(f"No Android device {device!r} is connected", f"Connected: {', '.join(n for _, n in on) or 'none'}. An emulator has to be running")
        return hit[0]
    if len(on) != 1:
        why = f"Not usable: {', '.join(other)}; unlock the phone and allow USB debugging. " if other else ""
        raise UserError("Several Android devices are connected" if on else "No Android device is connected", f"{why}{'Give options.device: ' + ', '.join(n for _, n in on) if on else 'Start an emulator, or connect a phone with USB debugging'}")
    return on[0]


def screen(serial: str) -> tuple[int, int]:
    """Pixels of the display as it is held; Maestro and uiautomator count in these."""
    said = shell(serial, "wm size")
    m = re.search(r"Override size: (\d+)x(\d+)", said) or re.search(r"Physical size: (\d+)x(\d+)", said)
    if not m:
        raise UserError(f"The size of the screen is not known: {said[:200]}")
    return int(m.group(1)), int(m.group(2))


@contextlib.contextmanager
def ready(serial: str, clean: bool = True, dark: bool | None = None, app: str | None = None, locale: str | None = None) -> Iterator[None]:
    """A tidy status bar, the theme and the language of one app; afterwards everything is as it was."""
    undo: list[str] = []
    demo = "am broadcast -a com.android.systemui.demo -e command"
    try:
        if clean:
            was = shell(serial, "settings get global sysui_demo_allowed")
            undo += [f"{demo} exit", "settings delete global sysui_demo_allowed" if was in ("null", "") else f"settings put global sysui_demo_allowed {was}"]
            shell(serial, "; ".join(["settings put global sysui_demo_allowed 1", *(f"{demo} {q} >/dev/null" for q in STATUS_BAR)]))
        if dark is not None:
            m = re.search(r"Night mode: (\w+)", shell(serial, "cmd uimode night"))
            if m and m.group(1) != ("yes" if dark else "no"):
                undo.append(f"cmd uimode night {m.group(1)}")
                shell(serial, f"cmd uimode night {'yes' if dark else 'no'}")
        if app and locale:
            if not re.fullmatch(r"[\w.]+", app) or not re.fullmatch(r"[\w-]+", locale):
                raise UserError(f"Not an app or a language: {app}, {locale}")
            m = re.search(r"\[(.*?)\]", shell(serial, f"cmd locale get-app-locales {app}"))
            if m is None:
                raise UserError("This version of Android cannot set the language of one app", "Android 13 or newer can; or switch the language inside the flow, ${MAESTRO_LANG} says which")
            undo.append(f"cmd locale set-app-locales {app} --locales '{m.group(1)}'")
            shell(serial, f"cmd locale set-app-locales {app} --locales {locale}")
        yield
    finally:
        for c in reversed(undo):
            with contextlib.suppress(UserError):
                shell(serial, c)


def picture(serial: str) -> bytes:
    """The screen as PNG in full resolution."""
    raw = _adb("-s", serial, "exec-out", "screencap", "-p", timeout=60)
    at = raw.find(b"\x89PNG")  # some phones print a warning first
    if at < 0:
        raise UserError(f"The device gave no picture: {raw[:200].decode(errors='replace')}")
    return raw[at:]


def boxes(serial: str, size: tuple[int, int]) -> list[dict[str, Any]] | None:
    """What is on the screen and where, as Android itself names it. None when it does not tell."""
    try:
        said = shell(serial, "uiautomator dump /dev/tty", timeout=40)
    except UserError:
        return None
    return elements(said, size)


def elements(said: str, size: tuple[int, int]) -> list[dict[str, Any]] | None:
    m = re.search(r"<hierarchy.*</hierarchy>", said, re.DOTALL)
    if not m:
        return None
    try:
        tree = ET.fromstring(m.group(0))
    except ET.ParseError:
        return None
    out, (w, h) = [], size
    for e in tree.iter("node"):
        words = [q for n in e.iter("node") for q in (n.get("text") or n.get("content-desc"),) if q] if e.get("clickable") == "true" else []
        label = " ".join((e.get("text") or e.get("content-desc") or " ".join(words)).split())
        b = [int(q) for q in re.findall(r"-?\d+", e.get("bounds", ""))]
        if not label or len(b) != 4 or b[2] - b[0] < 4 or b[3] - b[1] < 4 or e.get("password") == "true":
            continue
        cls = (e.get("class") or "").rsplit(".", 1)[-1]
        kind = "field" if "EditText" in cls else "button" if e.get("clickable") == "true" else "picture" if "Image" in cls else "text"
        box = [round(min(1.0, max(0.0, v / (h if k % 2 else w))), 5) for k, v in enumerate(b)]
        if not any(q["label"] == label and max(abs(x - y) for x, y in zip(q["box"], box, strict=True)) < 0.002 for q in out):
            out.append({"label": label, "box": box, "kind": kind})
    return out[:200]


def host_minus_device(serial: str) -> float:
    """How far this Mac's clock is ahead of the device's; the quickest of a few answers is the most exact."""
    best = (9.0, 0.0)
    for _ in range(6):
        a = time.time()
        said = shell(serial, "echo ${EPOCHREALTIME:-$(date +%s.%N)}")
        b = time.time()
        with contextlib.suppress(ValueError):
            best = min(best, (b - a, (a + b) / 2 - float(said.split()[-1])))
    if best[0] > 5:
        raise UserError("The clock of the Android device cannot be read")
    return best[1]


def stamps(raw: bytes, real_minus_uptime: float = 0.0) -> list[float]:
    """The moment of every picture on the clock of the device, from what screenrecord left in the file. Empty when it left nothing."""
    at = raw.rfind(STAMPS[0])
    if at >= 0:
        version, offset, n = struct.unpack_from("<IqI", raw, at + 16)
        if version == 2 and at + 32 + 8 * n <= len(raw):
            return [(q + offset) / 1e9 for q in struct.unpack_from(f"<{n}Q", raw, at + 32)]
    at = raw.rfind(STAMPS[1])
    if at >= 0 and real_minus_uptime:
        n = struct.unpack_from("<I", raw, at + 16)[0]
        if at + 20 + 8 * n <= len(raw):
            return [q / 1e6 + real_minus_uptime for q in struct.unpack_from(f"<{n}Q", raw, at + 20)]
    return []


class _Camera:
    """Android's own recorder. It writes a picture only when the screen changes."""

    def __init__(self, serial: str, seconds: float | None):
        self.serial, self.far = serial, f"/data/local/tmp/framewright-{os.getpid()}-{time.time_ns() % 10**9}.mp4"
        endless = "remove the time limit" in shell(serial, "screenrecord --help 2>&1; true")
        if seconds and seconds > LONGEST - 2 and not endless:
            raise UserError(f"This Android records at most {LONGEST} s at a time", "Record it in several parts")
        self.limit = 0 if endless else LONGEST
        self.p = subprocess.Popen([adb(), "-s", serial, "shell", f"echo pid $$; exec screenrecord --bit-rate 24000000 --time-limit {self.limit} {self.far}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.said: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        self.start = 0.0  # only used when the file does not say it better
        until = time.time() + 15
        while time.time() < until and self.p.poll() is None and not self.start:
            asked = time.time()
            if shell(serial, f"stat -c %s {self.far} 2>/dev/null || echo 0") not in ("0", ""):
                self.start = asked
            else:
                time.sleep(0.05)
        if not self.start:
            self.stop()
            raise UserError(f"The Android device could not be recorded: {' '.join(self.said)[-300:] or 'it did not answer'}", "Is another recording running on it?")

    def _read(self) -> None:
        assert self.p.stdout
        self.said.extend(line.strip() for line in self.p.stdout)

    def stop(self) -> None:
        pid = next((q.split()[1] for q in self.said if re.fullmatch(r"pid \d+", q)), None)
        if self.p.poll() is None and pid:
            with contextlib.suppress(UserError):
                shell(self.serial, f"kill -2 {pid}")
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()

    def fetch(self, out: Path) -> None:
        try:
            _adb("-s", self.serial, "pull", self.far, str(out), timeout=300)
        finally:
            self.drop()

    def drop(self) -> None:
        with contextlib.suppress(UserError):
            shell(self.serial, f"rm -f {self.far}")


class _Fingers:
    """The touches of a person, read from the glass. What a flow taps does not pass here; its log says it."""

    def __init__(self, serial: str):
        self.ranges = ranges(shell(serial, "getevent -lp 2>/dev/null; true"))
        self.lines: list[tuple[float, str]] = []
        self.p = subprocess.Popen([adb(), "-s", serial, "shell", "getevent -lt"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) if self.ranges else None
        self._th = threading.Thread(target=self._read, daemon=True)
        self._th.start()

    def _read(self) -> None:
        if self.p and self.p.stdout:
            for line in self.p.stdout:
                self.lines.append((time.time(), line))

    def stop(self) -> list[dict[str, Any]]:
        if self.p:
            self.p.terminate()
            self.p.wait(5)
        self._th.join(5)
        return touches(self.lines, self.ranges)


def ranges(said: str) -> dict[str, tuple[int, int]]:
    """The largest x and y of every touch screen, by its device file."""
    out = {}
    for part in re.split(r"add device \d+: ", said)[1:]:
        m = {k: re.search(rf"ABS_MT_POSITION_{k}\s*: value -?\d+, min -?\d+, max (\d+)", part) for k in "XY"}
        if m["X"] and m["Y"] and int(m["X"][1]) and int(m["Y"][1]):
            out[part.split()[0]] = (int(m["X"][1]), int(m["Y"][1]))
    return out


def touches(lines: list[tuple[float, str]], limits: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    """Taps and swipes of the first finger: [{t, end, do, label, off, x, y}], in this Mac's time."""
    seen = []
    for came, line in lines:
        m = re.match(r"\[\s*(\d+\.\d+)\]\s+(\S+?):\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if m and m[2] in limits:
            seen.append((came, float(m[1]), m[2], m[4], m[5]))
    if not seen:
        return []
    ahead = min(came - t for came, t, *_ in seen)  # the line that travelled fastest
    out: list[dict[str, Any]] = []
    down: dict[str, Any] | None = None
    at: dict[str, float] = {}
    slot = 0
    for _, t, dev, code, value in seen:
        if code == "ABS_MT_SLOT":
            slot = int(value, 16)
        elif slot:
            continue
        elif code in ("ABS_MT_POSITION_X", "ABS_MT_POSITION_Y"):
            at[code[-1]] = min(1.0, int(value, 16) / limits[dev]["XY".index(code[-1])])
        elif code == "ABS_MT_TRACKING_ID" and value != "ffffffff":
            down = {"t": t + ahead}
        elif code == "SYN_REPORT" and down is not None and len(at) == 2:
            down.setdefault("from", (at["X"], at["Y"]))
            down["to"] = (at["X"], at["Y"])
        elif code == "ABS_MT_TRACKING_ID" and down and "from" in down:
            (x0, y0), (x1, y1) = down["from"], down["to"]
            moved = abs(x1 - x0) + abs(y1 - y0) > 0.04
            n = sum(q["do"] == "tap" for q in out) + 1
            out.append({"t": down["t"], "end": t + ahead, "off": False, **({"do": "scroll", "label": "swipe"} if moved else {"do": "tap", "label": f"tap {n}", "x": round(x0, 4), "y": round(y0, 4)})})
            down = None
    return out


def on_the_picture(did: list[dict[str, Any]], times: list[float]) -> None:
    """A flow's log says when a tap was sent, not when it landed. If the screen stood still until then, its first answer shows the moment."""
    for c in did:
        if c["do"] != "tap" or "x" not in c:
            continue
        i = bisect.bisect_right(times, c["t"])
        if i < len(times) and times[i] - c["t"] < 0.6 and (i == 0 or c["t"] - times[i - 1] > 0.15):
            c["t"] = max(c["t"], times[i] - 0.03)


def record(out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], device: str | None = None, flow: str | None = None, seconds: float | None = None, private: list[str] | None = None, env: dict[str, str] | None = None, still: float = 1.2, clean_status_bar: bool = True, fps: float = 60.0, timeout: float = 600.0) -> Film:
    """Film an Android device for some seconds, or while a flow runs. private: environment variables the flow reads as ${NAME}."""
    hidden = secrets.read(private or [])
    return leave(hidden, lambda: _record(out, tell, cancelled, device, flow, seconds, hidden, env or {}, still, clean_status_bar, fps, timeout))


def _record(out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], device: str | None, flow: str | None, seconds: float | None, hidden: dict[str, str], env: dict[str, str], still: float, clean_status_bar: bool, fps: float, timeout: float) -> Film:
    from .ios import develop, run_flow, shots_of, unseen, wait
    from .timeline import video_times

    path = Path(flow).expanduser() if flow else None
    if path and not path.is_file():
        raise UserError(f"No flow file {flow}", "steps is the path of a Maestro .yaml file for an Android recording")
    serial, name = pick(device)
    raw = out.with_suffix(".phone.mp4")
    notes = []
    try:
        with tempfile.TemporaryDirectory(prefix="fw-flow-") as d, ready(serial, clean_status_bar):
            folder, size = Path(d), screen(serial)
            ahead = host_minus_device(serial)
            up = 0.0
            with contextlib.suppress(UserError, ValueError, IndexError):
                q = shell(serial, "cat /proc/uptime; echo ${EPOCHREALTIME:-$(date +%s.%N)}").split()
                up = float(q[-1]) - float(q[0])
            tell(0.05, f"recording {name}")
            cam = _Camera(serial, seconds if not flow else None)
            fingers: _Fingers | None = None
            did: list[dict[str, Any]] = []
            try:
                fingers = None if flow else _Fingers(serial)
                if path:
                    run_flow(serial, path, folder, env, hidden, cancelled, timeout, lambda: picture(serial), out.with_name("stopped.png"))
                    time.sleep(0.5)
                else:
                    wait(seconds or 0, name, tell, cancelled)
                tell(0.65, "fetching the recording")
            except BaseException:
                cam.stop()
                cam.drop()
                raise
            finally:
                cam.stop()
                did = fingers.stop() if fingers else []
            stopped = time.time()
            cam.fetch(raw)
            shots = shots_of(folder) if flow else []
            if flow:
                did = _did(folder, size)
        tell(0.7, "reading the recording")
        own, when = video_times(raw), stamps(raw.read_bytes(), up)
        if not own:
            raise UserError("The Android device recorded no picture", "A picture comes only when the screen changes; do something on it")
        start = when[0] + ahead - own[0] if when else cam.start
        if not when:
            notes.append("This device does not say when its pictures were taken, so taps may be off by up to half a second")
        from ..media.probe import probe

        a = probe(raw)
        if (a.width > a.height) != (size[0] > size[1]):
            size = (size[1], size[0])
            if not flow and any("x" in q for q in did):
                did = [{k: v for k, v in q.items() if k not in "xy"} for q in did]
        if flow:
            on_the_picture(did, [start + t for t in own])
        elif seconds:
            stopped = start + seconds
        if (length := own[-1]) > LONGEST - 1 and cam.limit:
            notes.append(f"Android stopped recording after {length:.0f} s; what came later is missing")
            stopped = min(stopped, start + length)
            did = [q for q in did if q["t"] < stopped]
        film = develop(raw, out, start, stopped, did, (a.width // 2 * 2, a.height // 2 * 2), fps, still if flow else None, None if flow else seconds, tell)
    finally:
        raw.unlink(missing_ok=True)
    film.shots = shots
    film.notes = [UNTRIED, *notes, *film.notes, *unseen(hidden)]
    if max(a.width, a.height) < max(size):
        film.notes.append(f"The device could only film {a.width}x{a.height} of its {size[0]}x{size[1]} pixels")
    if flow and not did:
        film.notes.append("Maestro left no list of what it did, so the log has no taps")
    return film


def _did(folder: Path, size: tuple[int, int]) -> list[dict[str, Any]]:
    from .ios import read_commands

    return read_commands(folder, 1.0, size)
