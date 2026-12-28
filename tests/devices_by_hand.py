"""The recorder on a real simulator and a real Android emulator. Not part of the test suite: it boots a device.

    python tests/devices_by_hand.py ios        about 5 minutes, 4 GB of memory
    python tests/devices_by_hand.py android    about 10 minutes, 4 GB of memory (the emulator itself gets 2 GB)
    ... --dry                                  makes and deletes the device without booting it

It makes a device of its own called framewright-test, uses only the settings app in it, and deletes it. No other device is touched. Every line
starts with OK or FAILED; the films and pictures stay in the folder named at the end, to be looked at."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

HOME = Path(tempfile.mkdtemp(prefix="fw-devices-"))
os.environ["FRAMEWRIGHT_HOME"] = str(HOME / "framewright")
sys.path.insert(0, str(Path(__file__).parent))

from framewright.capture import android, ios, log
from framewright.core.errors import UserError
from framewright.server.engine import Engine
from framewright.server.tools import call
from record_help import pixels

NAME, PORT = "framewright-test", 5580
SDK = Path(os.environ.get("ANDROID_HOME") or "~/Library/Android/sdk").expanduser()
IMAGE = "system-images;android-35;google_apis;arm64-v8a"
FLOW = {
    "ios": "appId: com.apple.Preferences\n---\n- launchApp:\n    label: 'off: start'\n- tapOn:\n    text: General\n    label: general\n- takeScreenshot: general\n- tapOn:\n    text: About\n    label: about\n- waitForAnimationToEnd\n",
    "android": "appId: com.android.settings\n---\n- launchApp:\n    label: 'off: start'\n- tapOn:\n    text: 'Network.*'\n    label: general\n- takeScreenshot: general\n- tapOn:\n    text: 'Internet'\n    label: about\n- waitForAnimationToEnd\n",
}
bad = []


def check(what: str, ok: bool, more: object = "") -> None:
    print("OK    " if ok else "FAILED", what, more, flush=True)
    if not ok:
        bad.append(what)


def reaction(path: str, t: float, fps: float) -> float | None:
    """Seconds from a tap to the first change of the picture; None if it was moving before or nothing changed."""
    f = pixels(path, 90, 195).astype(int)
    a, b = round((t - 0.25) * fps), round((t + 1.0) * fps)
    first = next((i for i in range(max(0, a) + 1, min(b, len(f))) if np.abs(f[i] - f[max(0, a)]).max(-1).mean() > 0.4), None)
    return None if first is None else first / fps - t


def both(eng: Engine, on: str, app: str) -> str:
    """What is the same on both: a flow is filmed with its taps, stills come in both themes."""
    p = call(eng, "project_create", {"name": on, "format": "9:16", "fps": 60}).data["project"]
    flow = HOME / "flow.yaml"
    flow.write_text(FLOW[on])
    r = call(eng, "record", {"project": p, "what": on, "name": "flow", "steps": str(flow), "options": {"device": NAME}, "wait": 600}).data
    a = eng.store(p).doc.asset(r["asset"])
    print("      film", r["size"], r["duration"], "s", r.get("notes"))
    check("two taps are in the log", [c["label"] for c in r["taps"]] == ["general", "about"], r["taps"])
    for c in r["taps"]:
        gap = reaction(a.path, c["t"], a.fps)
        check(f"the picture answers to '{c['label']}' within -0.05 and 0.35 s", gap is not None and -0.05 <= gap <= 0.35, gap)
    check("the still of the flow is there", len(r.get("shots", [])) == 1, r.get("shots"))
    r = call(eng, "record", {"project": p, "what": "stills", "name": "themes", "steps": str(flow), "options": {"on": on, "devices": [NAME], "themes": ["light", "dark"]}, "wait": 600}).data
    doc = eng.store(p).doc
    light, dark = (np.asarray(Image.open(q.path).convert("L")).mean() for v in (False, True) for q in log.shots(doc, "general", dark=v, on=on)[-1:])
    check("light and dark differ", bool(light - dark > 60), (round(light), round(dark), r.get("failed")))
    r = call(eng, "record", {"project": p, "what": "stills", "name": "now", "options": {"on": on, "devices": [NAME], "app": app, "locales": ["ro-RO", "en-GB"]}, "wait": 600}).data
    doc = eng.store(p).doc
    words = [{b["label"] for b in (log.load(eng.store(p).folder, q.id) or {})["boxes"]} for q in log.shots(doc, "screen", on=on)]
    check("the app speaks two languages", len(words) == 2 and len(words[0] & words[1]) < 0.5 * len(words[0]), [sorted(w)[:4] for w in words])
    return p


def on_ios(dry: bool) -> None:
    kinds = re.findall(r"^(iPhone \d+ Pro) \((\S+)\)$", ios.simctl("list", "devicetypes"), re.MULTILINE)
    runtime = re.findall(r"(com\.apple\.CoreSimulator\.SimRuntime\.iOS\S+)", ios.simctl("list", "runtimes"))[-1]
    kind = max(kinds, key=lambda k: int(re.findall(r"\d+", k[0])[0]))
    udid = ios.simctl("create", NAME, kind[1], runtime).strip()
    print("      made", kind[0], runtime, udid)
    try:
        if dry:
            return
        eng = Engine()
        with ios.ready(udid, False, lambda f, m: None):  # stays on for all checks
            ios.simctl("ui", udid, "appearance", "light")
            both(eng, "ios", "com.apple.Preferences")
            check("the status bar is as before", "9:41" not in ios.simctl("status_bar", udid, "list"))
            check("the theme is as before", ios.simctl("ui", udid, "appearance").strip() == "light")
        check("it is off again", ios.pick(udid)[2] is False)
    finally:
        ios.simctl("delete", udid)


def on_android(dry: bool) -> None:
    env = {**os.environ, "ANDROID_AVD_HOME": str(HOME / "avd"), "JAVA_HOME": ios.java17(), "ANDROID_HOME": str(SDK), "ANDROID_SDK_ROOT": str(SDK)}
    (HOME / "avd").mkdir()
    subprocess.run([str(SDK / "cmdline-tools/latest/bin/avdmanager"), "create", "avd", "-n", NAME, "-k", IMAGE, "-d", "pixel_9a"], input="no\n", text=True, env=env, check=True, capture_output=True)
    print("      made", subprocess.run([str(SDK / "emulator/emulator"), "-list-avds"], env=env, capture_output=True, text=True, check=True).stdout.split())
    if dry:
        return
    serial = f"emulator-{PORT}"
    p = subprocess.Popen([str(SDK / "emulator/emulator"), "-avd", NAME, "-port", str(PORT), "-no-window", "-no-audio", "-no-boot-anim", "-no-snapshot", "-memory", "2048", "-cores", "4"], env=env, stdout=(HOME / "emulator.log").open("w"), stderr=subprocess.STDOUT)
    try:
        until = time.time() + 300
        while time.time() < until and p.poll() is None:
            with contextlib.suppress(UserError):
                if android.shell(serial, "getprop sys.boot_completed") == "1":
                    break
            time.sleep(2)
        else:
            raise SystemExit(f"The emulator did not start, see {HOME}/emulator.log")
        time.sleep(10)
        eng = Engine()
        before = android.shell(serial, "settings get global sysui_demo_allowed; cmd uimode night; cmd locale get-app-locales com.android.settings")
        project = both(eng, "android", "com.android.settings")
        w, h = android.screen(serial)
        android.shell(serial, "input keyevent KEYCODE_HOME")

        def fingers() -> None:  # through the glass, as a person would
            for t in (3.0, 5.0):
                time.sleep(max(0.0, began + t - time.time()))
                for down in (1, 0):
                    android._adb("-s", serial, "emu", "event", "mouse", str(w // 2), str(round(h * 0.93)), "0", str(down))
                    time.sleep(0.08)

        began = time.time()
        threading.Thread(target=fingers, daemon=True).start()
        r = call(eng, "record", {"project": project, "what": "android", "name": "by hand", "seconds": 8, "options": {"device": NAME}, "wait": 300}).data
        check("the taps of a finger are in the log", len(r["taps"]) >= 1 and all(abs(c["x"] - 0.5) < 0.03 and abs(c["y"] - 0.93) < 0.03 for c in r["taps"]), r["taps"])
        check("the pictures carry their times", not any("does not say when" in n for n in r["notes"]))
        check("everything is as before", android.shell(serial, "settings get global sysui_demo_allowed; cmd uimode night; cmd locale get-app-locales com.android.settings") == before, before)
        check("nothing of ours is left on it", "framewright" not in android.shell(serial, "ls /data/local/tmp"))
    finally:
        p.terminate()
        p.wait(60)


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    {"ios": on_ios, "android": on_android}[sys.argv[1]](dry)
    if dry:
        subprocess.run(["rm", "-rf", str(HOME)], check=True)
    else:
        print("\nLook at the films and pictures in", HOME, "and then delete that folder")
    print("FAILED: " + ", ".join(bad) if bad else "all passed" if not dry else "the device could be made and deleted")
    sys.exit(bool(bad))
