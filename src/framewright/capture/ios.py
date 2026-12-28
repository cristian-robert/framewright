"""Records an iOS simulator, on its own or while a Maestro flow runs in it, and turns what Maestro did into the recording log."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from . import secrets
from .log import Film, Shot, leave
from .timeline import Clock, distinct, encode, grid, replay, tighten, video_times

STAMP_LAG = 0.02  # "Recording started" is printed this long after the first picture (measured: 17 to 21 ms)
TOUCH_LAG = 0.01  # from the driver's log line to the finger on the glass
MOVES = {"swipeCommand", "scrollCommand", "scrollUntilVisible", "scrollUntilVisibleCommand"}
KINDS = {
    "tapOnElement": "tap", "tapOnElementCommand": "tap", "tapOnPointV2Command": "tap", "tapOnPoint": "tap", "doubleTapOnElement": "tap", "inputTextCommand": "type", "inputRandomTextCommand": "type", "eraseTextCommand": "type",
    "assertConditionCommand": "wait", "waitForAnimationToEndCommand": "wait", "openLinkCommand": "open", "launchAppCommand": "open", "pressKeyCommand": "press", "backPressCommand": "press", "hideKeyboardCommand": "press",
    **dict.fromkeys(MOVES, "scroll"),
}  # fmt: skip
OFF = re.compile(r"^\s*off(?: camera)?\s*:\s*", re.IGNORECASE)


def simctl(*args: str, timeout: float = 60) -> str:
    try:
        r = subprocess.run(["xcrun", "simctl", *args], capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        raise UserError("The iOS simulator is not installed", "Install Xcode and run: xcode-select --install") from None
    except subprocess.TimeoutExpired:
        raise UserError(f"The simulator did not answer to {args[0]} within {timeout:.0f} s", "Restart it, or try again when the Mac is less busy") from None
    if r.returncode:
        raise UserError(f"simctl {args[0]} failed: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout


def pick(device: str | None) -> tuple[str, str, bool]:
    """(udid, name, booted) of the simulator that was asked for; without a name, the only one that is running."""
    all_ = [d for ds in json.loads(simctl("list", "devices", "-j"))["devices"].values() for d in ds if d.get("isAvailable")]
    on = [d for d in all_ if d["state"] == "Booted"]
    if device:
        hit = [d for d in all_ if device in (d["udid"], d["name"])]
        if not hit:
            raise UserError(f"No simulator {device!r}", f"There are: {', '.join(d['name'] for d in all_)}")
        d = next((q for q in hit if q["state"] == "Booted"), hit[0])
        return d["udid"], d["name"], d["state"] == "Booted"
    if len(on) != 1:
        raise UserError("Several simulators are running" if on else "No simulator is running", f"Give options.device: {', '.join(d['name'] for d in on or all_)}")
    return on[0]["udid"], on[0]["name"], True


def pixels_per_point(udid: str) -> float:
    """Pixels per point of the main screen; Maestro counts in points."""
    m = re.search(r"Display class: 0.*?Preferred UI Scale: (\d+)", simctl("io", udid, "enumerate"), re.DOTALL)
    return float(m.group(1)) if m else 3.0


class _Camera:
    """simctl's own recorder. It writes a picture only when the screen changes."""

    def __init__(self, udid: str, out: Path):
        self.start = 0.0
        self.said: list[str] = []
        self._on = threading.Event()
        self.p = subprocess.Popen(["xcrun", "simctl", "io", udid, "recordVideo", "--codec=h264", "--force", str(out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        if not self._on.wait(40) or not self.start:
            self.stop()
            raise UserError(f"The simulator could not be recorded: {' '.join(self.said)[-300:] or 'it did not answer'}", "Is another recording of this simulator running?")

    def _read(self) -> None:
        assert self.p.stdout
        for line in self.p.stdout:
            if "Recording started" in line:
                self.start = time.time() - STAMP_LAG
                self._on.set()
            self.said.append(line.strip())
        self._on.set()

    def stop(self) -> None:
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)
            try:
                self.p.wait(40)
            except subprocess.TimeoutExpired:
                self.p.kill()


def java17() -> str:
    r = subprocess.run(["/usr/libexec/java_home", "-F", "-v", "17"], capture_output=True, text=True, check=False)
    home = r.stdout.strip()
    if r.returncode or not home:
        raise UserError("Maestro needs Java 17, and it is not installed", "brew install --cask corretto@17")
    return home


def for_flow(names: Iterable[str]) -> None:
    """A flow sees the variables called MAESTRO_...; anything else would change how Maestro and Java themselves run."""
    bad = [n for n in names if not re.fullmatch(r"MAESTRO_[A-Za-z0-9_]+", n) or n.startswith("MAESTRO_CLI_") or n == "MAESTRO_OPTS"]
    if bad:
        raise UserError(f"Not a variable for a flow: {', '.join(sorted(bad))}", "Use names such as MAESTRO_EMAIL, and ${MAESTRO_EMAIL} in the flow")


def _maestro(udid: str, flow: Path, folder: Path, env: dict[str, str], cancelled: Callable[[], bool], limit: float) -> tuple[int, str]:
    """Run a flow. Maestro needs a terminal, so it gets one; returns its exit code and the end of what it printed."""
    exe = Path("~/.maestro/bin/maestro").expanduser()
    found = str(exe) if exe.exists() else shutil.which("maestro")
    if not found:
        raise UserError("Maestro is not installed", "curl -Ls https://get.maestro.mobile.dev | bash, or record without a flow: seconds=20")
    ours, theirs = pty.openpty()
    for_flow(env)
    full = {**os.environ, **env, "JAVA_HOME": java17(), "MAESTRO_CLI_NO_ANALYTICS": "1", "MAESTRO_CLI_ANALYSIS_NOTIFICATION_DISABLED": "true"}
    p = subprocess.Popen([found, "--device", udid, "test", "--test-output-dir", str(folder), "--debug-output", str(folder / "debug"), str(flow)], stdin=theirs, stdout=theirs, stderr=theirs, env=full, cwd=flow.parent, start_new_session=True)
    os.close(theirs)
    said, t0 = b"", time.time()
    try:
        while p.poll() is None:
            if cancelled():
                from ..ai.registry import Cancelled

                raise Cancelled
            if time.time() - t0 > limit:
                raise UserError(f"The flow took longer than {limit:.0f} s", "Give options.timeout in seconds if that is expected")
            if select.select([ours], [], [], 0.3)[0]:
                try:
                    said = (said + os.read(ours, 65536))[-20000:]
                except OSError:  # the other end is closed: Maestro is done
                    break
        code = p.wait(20)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(10)
        os.close(ours)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", said.decode(errors="replace"))
    return code, "\n".join(q.strip() for q in text.splitlines() if q.strip(" ║\r"))


def read_commands(folder: Path, scale: float, size: tuple[int, int]) -> list[dict[str, Any]]:
    """What a flow did, in real time: [{t, end, do, label, off, x, y, box}], from the files Maestro leaves behind."""
    f = next(iter(sorted(folder.rglob("commands*.json"), key=lambda q: -q.stat().st_mtime)), None)
    if f is None:
        return []
    raw = json.loads(f.read_text())
    if not raw:
        return []
    day = dt.datetime.fromtimestamp(raw[0]["metadata"]["timestamp"] / 1000)
    texts = {q: q.read_text(errors="replace") for q in folder.rglob("*.log") if "simulator" not in q.name}
    touches: list[tuple[float, float, float]] = []
    boxes: list[tuple[float, list[float]]] = []
    tries: list[tuple[float, float, float]] = []
    for text in texts.values():
        for m in re.finditer(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)([+-]\d{4}) .*?\] (?:Tapping|Double tapping|Long pressing|Pressing) (-?[\d.]+), (-?[\d.]+)", text, re.MULTILINE):
            touches.append((dt.datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d %H:%M:%S.%f%z").timestamp() + TOUCH_LAG, float(m.group(3)), float(m.group(4))))
        for m in re.finditer(r"^(\d\d):(\d\d):(\d\d)\.(\d{3}) (.*)$", text, re.MULTILINE):
            line = m.group(5)
            at = re.search(r"Tapping on element: .*?bounds=\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", line)
            aim = re.search(r"(Try t|T)apping at \((-?\d+), (-?\d+)\)", line)  # the second wording is Android's
            if not at and not aim:
                continue
            t = day.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3)), microsecond=int(m.group(4)) * 1000).timestamp()
            if t < day.timestamp() - 3600:  # past midnight
                t += 86400
            if at:
                boxes.append((t, [float(q) for q in at.groups()]))
            elif aim:
                tries.append((t + (0.4 if aim.group(1) == "Try t" else 0.05), float(aim.group(2)), float(aim.group(3))))
    w, h = size[0] / scale, size[1] / scale
    out = []
    for c in raw:
        meta, (name, cmd) = c["metadata"], next(iter(c["command"].items()))
        do = KINDS.get(name)
        if not do or meta.get("status") != "COMPLETED":
            continue
        a, b = meta["timestamp"] / 1000, (meta["timestamp"] + meta.get("duration", 0)) / 1000
        label = str(cmd.get("label") or _named(cmd) or "")
        one: dict[str, Any] = {"t": a, "end": b, "do": do, "label": OFF.sub("", label), "off": bool(OFF.match(label))}
        if do == "tap":
            hit = next((q for q in touches if a <= q[0] <= b + 0.1), None) or next((q for q in tries if a <= q[0] <= b + 0.5), None)
            if hit is None and (m := re.fullmatch(r"\s*(\d+)%\s*,\s*(\d+)%\s*", str(cmd.get("point", "")))):
                hit = (a + 0.3, int(m.group(1)) / 100 * w, int(m.group(2)) / 100 * h)
            if hit:
                one |= {"t": hit[0], "x": round(hit[1] / w, 4), "y": round(hit[2] / h, 4)}
            box = next((q for t, q in boxes if a <= t <= b), None)
            if box:
                one["box"] = [round(min(1.0, max(0.0, v / (h if k % 2 else w))), 4) for k, v in enumerate(box)]
        out.append(one)
    return out


def _named(cmd: dict[str, Any]) -> str | None:
    """What a command without a label points at, in the words of the flow. Never what is typed."""
    s = cmd.get("selector") or (cmd.get("condition") or {}).get("visible") or (cmd.get("condition") or {}).get("notVisible") or {}
    return s.get("textRegex") or s.get("idRegex") or (str(cmd["link"]).split("?")[0].split("#")[0] if cmd.get("link") else None) or cmd.get("appId") or cmd.get("point") or str(cmd.get("code") or "").capitalize() or None


def _failure(folder: Path) -> str:
    f = next(iter(folder.rglob("commands*.json")), None)
    for c in json.loads(f.read_text()) if f else []:
        if c["metadata"].get("status") == "FAILED":
            cmd = next(iter(c["command"].values()))
            err = c["metadata"].get("error") or {}
            return f"{cmd.get('label') or _named(cmd) or next(iter(c['command']))}: {err.get('message', 'failed') if isinstance(err, dict) else err}"
    return ""


def run_flow(device: str, flow: Path, folder: Path, env: dict[str, str], hidden: dict[str, str], cancelled: Callable[[], bool], timeout: float, picture: Callable[[], bytes], keep: Path) -> None:
    """Carry out a flow; when it stops, say where and keep a picture of that moment, unless a private value can be read on it."""
    code, said = _maestro(device, flow, folder, {**env, **hidden}, cancelled, timeout)
    if code:
        png = picture()
        if shown := secrets.found([q["label"] for q in words(png)], hidden) if hidden else []:
            see = f"No picture was kept: the screen shows the value of {', '.join(shown)} as readable text"
        else:
            keep.write_bytes(png)
            see = f"The screen at that moment: {keep}"
        raise UserError(f"The flow stopped (exit {code}): {_failure(folder) or secrets.scrub(said, list(hidden.values()))[-500:]}", see)


def shots_of(folder: Path) -> list[Shot]:
    """The pictures a flow took with takeScreenshot, named by its label or path."""
    out: list[Shot] = []
    for f in sorted(folder.rglob("commands*.json")):
        for c in json.loads(f.read_text()):
            name, cmd = next(iter(c["command"].items()))
            if name != "takeScreenshotCommand" or c["metadata"].get("status") != "COMPLETED":
                continue
            made = [q["path"] for q in c["metadata"].get("artifacts") or [] if q.get("type") == "TAKE_SCREENSHOT"]
            png = next((q for q in (f.parent / (made[0] if made else ""), f.parent / "takeScreenshot" / f"{cmd.get('path')}.png") if q.is_file()), None)
            if png:
                label, data = str(cmd.get("label") or cmd.get("path")), png.read_bytes()
                if any(q.label.casefold() == label.casefold() for q in out):
                    label = f"{label} {len(out) + 1}"
                out.append(shot(label, data, words(data), element=bool(cmd.get("cropOn"))))
    return out


def shot(label: str, png: bytes, boxes: list[dict[str, Any]], scale: float = 0.0, element: bool = False) -> Shot:
    import io

    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        w, h = im.size
    return Shot(label, png, (w, h), boxes, scale or (3.0 if min(w, h) >= 1000 else 2.0), element)


def words(png: bytes) -> list[dict[str, Any]]:
    """The texts in a picture with their places, read on this Mac. Empty when it cannot read."""
    import io

    import numpy as np
    from PIL import Image

    from ..ai._vision_apple import apple

    with Image.open(io.BytesIO(png)) as im:
        rgba = np.asarray(im.convert("RGBA"))
    try:
        got = apple().call("vision", img=np.ascontiguousarray(rgba[..., [2, 1, 0, 3]]), do=["text"], langs=[], min_height=0.0, words=False)["text"]
    except UserError:  # the helper is not built on this Mac
        return []
    return [{"label": q["text"].strip(), "box": [round(float(v), 5) for v in q["box"]], "kind": "text"} for q in got if q["conf"] >= 0.3 and q["text"].strip()]


def wait(seconds: float, name: str, tell: Callable[[float, str], None], cancelled: Callable[[], bool]) -> None:
    t0 = time.time()
    while (left := t0 + seconds + 0.15 - time.time()) > 0:
        if cancelled():
            from ..ai.registry import Cancelled

            raise Cancelled
        tell(0.05 + 0.6 * (1 - left / (seconds or 1)), f"recording {name}")
        time.sleep(min(0.3, left))


@contextlib.contextmanager
def ready(device: str | None, clean: bool, tell: Callable[[float, str], None], dark: bool | None = None) -> Iterator[tuple[str, str]]:
    """(udid, name) of a running simulator with a tidy status bar and the theme asked for; afterwards everything is as it was."""
    udid, name, was_on = pick(device)
    undo: list[tuple[str, ...]] = []
    try:
        if not was_on:
            tell(0.02, f"starting {name}")
            undo.append(("shutdown", udid))
            simctl("bootstatus", udid, "-b", timeout=300)
        if clean and len(simctl("status_bar", udid, "list").strip().splitlines()) <= 2:  # no overrides of somebody else
            undo.append(("status_bar", udid, "clear"))
            simctl("status_bar", udid, "override", "--time", "9:41", "--dataNetwork", "wifi", "--wifiMode", "active", "--wifiBars", "3", "--cellularMode", "active", "--cellularBars", "4", "--batteryState", "charged", "--batteryLevel", "100")
        if dark is not None:
            now = simctl("ui", udid, "appearance").strip()
            if now in ("light", "dark") and now != ("dark" if dark else "light"):
                undo.append(("ui", udid, "appearance", now))
                simctl("ui", udid, "appearance", "dark" if dark else "light")
        yield udid, name
    finally:
        for c in reversed(undo):
            with contextlib.suppress(UserError):
                simctl(*c)


def picture(udid: str) -> bytes:
    """The screen as PNG in full resolution."""
    with tempfile.TemporaryDirectory(prefix="fw-shot-") as d:
        f = Path(d) / "screen.png"
        simctl("io", udid, "screenshot", "--type=png", str(f))
        return f.read_bytes()


def record(out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], device: str | None = None, flow: str | None = None, seconds: float | None = None, private: list[str] | None = None, env: dict[str, str] | None = None, still: float = 1.2, clean_status_bar: bool = True, fps: float = 60.0, timeout: float = 600.0) -> Film:
    """Film a simulator for some seconds, or while a flow runs. private: environment variables the flow reads as ${NAME}."""
    hidden = secrets.read(private or [])
    return leave(hidden, lambda: _record(out, tell, cancelled, device, flow, seconds, hidden, env or {}, still, clean_status_bar, fps, timeout))


def unseen(hidden: dict[str, str]) -> list[str]:
    """What nobody has looked at in the film of an app."""
    return [f"Whether the app shows the value of {', '.join(hidden)} as readable text was only checked on stills, not in the film: look at it before you publish it"] if hidden else []


def _record(out: Path, tell: Callable[[float, str], None], cancelled: Callable[[], bool], device: str | None, flow: str | None, seconds: float | None, hidden: dict[str, str], env: dict[str, str], still: float, clean_status_bar: bool, fps: float, timeout: float) -> Film:
    if not flow and not seconds:
        raise UserError("Nothing says how long to record", "Give steps=<path of a Maestro flow .yaml> or seconds=20")
    path = Path(flow).expanduser() if flow else None
    if path and not path.is_file():
        raise UserError(f"No flow file {flow}", "steps is the path of a Maestro .yaml file for an iOS recording")
    raw = out.with_suffix(".sim.mp4")
    shots: list[Shot] = []
    try:
        with tempfile.TemporaryDirectory(prefix="fw-flow-") as d, ready(device, clean_status_bar, tell) as (udid, name):  # Maestro writes what it types into its logs: they are read and then gone
            folder = Path(d)
            scale = pixels_per_point(udid)
            tell(0.05, f"recording {name}")
            cam = _Camera(udid, raw)
            did: list[dict[str, Any]] = []
            try:
                if path:
                    run_flow(udid, path, folder, env, hidden, cancelled, timeout, lambda: picture(udid), out.with_name("stopped.png"))
                    time.sleep(0.5)
                else:
                    wait(seconds or 0, name, tell, cancelled)
            finally:
                cam.stop()
            stopped = time.time()
            if not raw.exists():
                raise UserError(f"The simulator gave no video: {' '.join(cam.said)[-300:]}", "Try again; open the Simulator app if it was running without a window")
            tell(0.7, "reading the recording")
            from ..media.probe import probe

            a = probe(raw)
            size = (a.width // 2 * 2, a.height // 2 * 2)
            if path:
                did, shots = read_commands(folder, scale, (a.width, a.height)), shots_of(folder)
        film = develop(raw, out, cam.start, stopped, did, size, fps, still if path else None, None if path else seconds, tell)
    finally:  # also when it was cancelled or something went wrong on the way
        raw.unlink(missing_ok=True)
    film.shots, film.notes = shots, [*film.notes, *unseen(hidden)]
    if path and not did:
        film.notes.append("Maestro left no list of what it did, so the log has no taps")
    return film


def develop(raw: Path, out: Path, start: float, stop: float, did: list[dict[str, Any]], size: tuple[int, int], fps: float, still: float | None, seconds: float | None, tell: Callable[[float, str], None]) -> Film:
    times = [start + t for t in video_times(raw)]
    clock = Clock(fps)
    notes = []
    if did and not seconds:
        for c in did:
            (clock.cut if c["off"] else clock.roll)(max(start, c["t"] - (0.6 if not clock.parts else 0.0)))
        if clock.rolling:
            clock.cut(min(stop, did[-1]["end"] + 1.0))
        if clock.length <= 0:
            raise UserError("Every command of the flow is off camera", 'Only commands whose label starts with "off:" are left out')
        if still:
            gone = tighten(times, clock, still, [c["t"] for c in did if c["do"] == "tap"])
            if gone > 0.5:
                notes.append(f"{gone:.1f} s in which nothing moved were left out; options.still sets how long a still picture may last ({still:g} s now)")
    else:
        clock.roll(start)
        clock.cut(start + seconds if seconds else stop)
    picks = grid(times, clock)
    encode(replay(raw, picks), len(picks), fps, size, out, ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", f"{size[0]}x{size[1]}"], tell=lambda f: tell(0.72 + 0.28 * f, "writing the video"))
    clicks, actions = [], []
    for c in did:
        t = clock.film(c["t"])
        if t is None or c["off"]:
            continue
        actions.append({"t": round(t, 3), "end": round(max(t, clock.filmed_until(c["end"])), 3), "do": c["do"], "label": c["label"]})
        if "x" in c:
            clicks.append({"t": round(t, 3), "x": c["x"], "y": c["y"], "label": c["label"], **({"box": c["box"]} if "box" in c else {})})
        elif c["do"] == "tap":
            notes.append(f"Where \"{c['label']}\" was tapped is not known")
    log = {"pointer": "touch", "size": list(size), "clicks": clicks, "actions": actions}
    # a command lasts longer than its movement, so the liveliest half second counts
    smooth = [round(max(distinct(picks, fps, (a["t"] + k / 10, a["t"] + k / 10 + 0.5)) for k in range(max(1, round((a["end"] - a["t"] - 0.5) * 10)))), 1) for a in actions if a["do"] == "scroll" and a["end"] - a["t"] > 0.5]
    return Film(log, len(picks) / fps, size, [], notes, smooth)
