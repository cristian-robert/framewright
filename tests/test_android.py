"""Android without a device: a stand-in for adb gives the answers Android gives, in the formats of its public sources. What only a real
device can show is not proven here."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from PIL import Image

from framewright.capture import android, ios, log
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg
from record_help import near

GETEVENT = """add device 1: /dev/input/event1
  name:     "virtio_input_multi_touch_1"
  events:
    KEY (0001): BTN_TOUCH
    ABS (0003): ABS_MT_SLOT           : value 0, min 0, max 9, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_X     : value 0, min 0, max 32767, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_Y     : value 0, min 0, max 32767, fuzz 0, flat 0, resolution 0
                ABS_MT_TRACKING_ID    : value 0, min 0, max 65535, fuzz 0, flat 0, resolution 0
add device 2: /dev/input/event0
  name:     "gpio-keys"
"""
SCREEN = """UI hierchary dumped to: /dev/tty
<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation="0"><node index="0" text="" class="android.widget.FrameLayout" content-desc="" clickable="false" password="false" bounds="[0,0][300,600]">
<node text="" class="android.view.View" content-desc="" clickable="true" password="false" bounds="[30,300][270,360]"><node text="Adaugă" class="android.widget.TextView" content-desc="" clickable="false" password="false" bounds="[120,315][180,345]"/></node>
<node text="hunter2" class="android.widget.EditText" content-desc="" clickable="true" password="true" bounds="[30,400][270,460]"/><node text="Name" class="android.widget.EditText" content-desc="" clickable="true" password="false" bounds="[30,480][270,540]"/></node></hierarchy>"""


def events(t, x, y, up=0.08):
    line = lambda s, code, v: f"[{s:15.6f}] /dev/input/event1: EV_ABS       {code:<20} {v}"
    return [line(t, "ABS_MT_TRACKING_ID", "00000007"), line(t, "ABS_MT_POSITION_X", f"{round(x * 32767):08x}"), line(t, "ABS_MT_POSITION_Y", f"{round(y * 32767):08x}"), line(t, "SYN_REPORT", "00000000"), line(t + up, "ABS_MT_TRACKING_ID", "ffffffff"), line(t + up, "SYN_REPORT", "00000000")]


FAKE = r'''#!{python}
import json, os, re, signal, struct, sys, time
from pathlib import Path
home = Path({home!r}); a = sys.argv[1:]; BEHIND = 100.0
with (home / "said.jsonl").open("a") as f: f.write(json.dumps(a) + "\n")
if a[0] == "devices": print("List of devices attached\nemulator-5599          device product:x model:sdk_gphone64 device:emu transport_id:1\nR5 unauthorized usb:1"); sys.exit()
a = a[2:]
if a[0] == "emu": print("framewright-test\nOK"); sys.exit()
if a[0] == "exec-out": sys.stdout.buffer.write(b"WARNING: linker\n" + (home / "screen.png").read_bytes()); sys.exit()
if a[0] == "pull":
    raw = (home / "base.mp4").read_bytes(); t0 = float((home / "began").read_text()) - BEHIND; up = 5000.0
    n = json.loads((home / "times.json").read_text())
    meta = b"#VV1NSC0PET1ME2#" + struct.pack("<IqI", 2, round((t0 - up) * 1e9), len(n)) + struct.pack(f"<{{len(n)}}Q", *[round((up + q) * 1e9) for q in n])
    Path(a[2]).write_bytes(raw + struct.pack(">I", 8 + len(meta)) + b"free" + meta); sys.exit()
c = a[1]
if "--help" in c: print("--time-limit TIME\n    Set the maximum recording time, in seconds.  Default is 180.")
elif c.startswith("echo pid"):
    print("pid", os.getpid(), flush=True); (home / "began").write_text(str(time.time()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit()); time.sleep(30)
elif c.startswith("kill -2"): os.kill(int(c.split()[-1]), signal.SIGTERM)
elif "stat -c" in c: print(100 if (home / "began").exists() else 0)
elif "getevent -lp" in c: print((home / "getevent.txt").read_text())
elif c == "getevent -lt":
    while not (home / "began").exists(): time.sleep(0.01)
    time.sleep(max(0, float((home / "began").read_text()) + 1.0 - time.time())); s = time.monotonic()
    for line in json.loads((home / "events.json").read_text()):
        at = s + float(re.match(r"\[\s*([\d.]+)\]", line)[1]); time.sleep(max(0, at - time.monotonic()))
        print(f"[{{at:15.6f}}]" + line.split("]", 1)[1], flush=True)
    time.sleep(30)
elif c.startswith("cat /proc/uptime"): print("5000.00 1\n", time.time() - BEHIND)
elif "EPOCHREALTIME" in c: print(time.time() - BEHIND)
elif c == "wm size": print("Physical size: 1080x2400\nOverride size: 300x600")
elif "uiautomator" in c: print((home / "screen.xml").read_text())
elif c == "cmd uimode night": print("Night mode: no")
elif c.startswith("cmd locale get"): print("Locales for ro.test.app for user 0 are [en-US]")
elif c == "settings get global sysui_demo_allowed": print("null")
'''


@pytest.fixture
def device(tmp_path, monkeypatch):
    home = tmp_path / "device"
    (home / "platform-tools").mkdir(parents=True)
    exe = home / "platform-tools" / "adb"
    exe.write_text(FAKE.format(python=sys.executable, home=str(home)))
    exe.chmod(0o755)
    monkeypatch.setenv("ANDROID_HOME", str(home))
    subprocess.run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=s=300x600:r=30:d=3", "-pix_fmt", "yuv420p", str(home / "base.mp4")], check=True)
    (home / "times.json").write_text(json.dumps([i / 30 for i in range(90)]))
    (home / "getevent.txt").write_text(GETEVENT)
    (home / "screen.xml").write_text(SCREEN)
    (home / "events.json").write_text(json.dumps(events(0.0, 0.5, 0.55) + events(0.6, 0.2, 0.9)))
    im = np.full((600, 300, 3), 255, np.uint8)
    im[300:360, 30:270] = (210, 43, 43)
    Image.fromarray(im).save(home / "screen.png")
    return home


def said(home):
    return [json.loads(q) for q in (home / "said.jsonl").read_text().splitlines()]


def call(engine, tool, args):
    from framewright.server.tools import call as c

    return c(engine, tool, args)


def test_a_few_seconds_are_filmed_with_the_taps_of_a_person(engine, device):
    p = call(engine, "project_create", {"name": "droid", "format": "9:16", "fps": 30}).data["project"]
    r = call(engine, "record", {"project": p, "what": "android", "seconds": 2, "options": {"fps": 30}})
    a = engine.store(p).doc.asset(r.data["asset"])
    assert (a.width, a.height, a.fps, round(a.duration, 1)) == (300, 600, 30, 2.0) and "framewright-test" in a.tags
    taps = r.data["taps"]
    assert [(round(c["x"], 2), round(c["y"], 2)) for c in taps] == [(0.5, 0.55), (0.2, 0.9)]
    assert abs(taps[0]["t"] - 1.0) < 0.12 and abs(taps[1]["t"] - taps[0]["t"] - 0.6) < 0.02  # the device's clock is 100 s behind
    cmds = [" ".join(q[2:]) for q in said(device)]
    assert any("clock -e hhmm 0941" in q for q in cmds) and any(q.endswith("command exit") for q in cmds) and "shell settings delete global sysui_demo_allowed" in cmds
    assert any("rm -f /data/local/tmp/framewright-" in q for q in cmds)


def test_a_still_in_two_languages_and_dark_leaves_the_device_as_it_was(engine, device):
    p = call(engine, "project_create", {"name": "droid stills", "format": "9:16", "fps": 30}).data["project"]
    r = call(engine, "record", {"project": p, "what": "stills", "name": "app", "options": {"on": "android", "app": "ro.test.app", "locales": ["ro-RO", "en-GB"], "themes": ["dark"], "settle": 0}})
    st = engine.store(p)
    a = log.shots(st.doc, "screen", locale="ro-RO", on="android")[0]
    assert len(r.data["shots"]) == 2 and (a.width, a.height) == (300, 600) and a.info["shot"]["size"] == "framewright-test" and a.info["shot"]["dark"]
    had = log.load(st.folder, a.id)
    x0, y0, x1, y1 = (round(v * s) for v, s in zip(log.box_of(had, "Adaugă"), (300, 600) * 2, strict=True))
    assert near(np.asarray(Image.open(a.path).convert("RGB"))[y0:y1, x0:x1], (210, 43, 43)).all() and "hunter2" not in json.dumps(had)
    cmds = [" ".join(q[3:]) for q in said(device)]
    assert cmds.index("cmd locale set-app-locales ro.test.app --locales ro-RO") < cmds.index("cmd locale set-app-locales ro.test.app --locales 'en-US'")
    assert cmds.count("cmd uimode night yes") == cmds.count("cmd uimode night no") == 2
    with pytest.raises(UserError, match="sizes"):
        call(engine, "record", {"project": p, "what": "stills", "options": {"on": "android", "sizes": ["desktop"]}})


def test_which_device_is_said_in_words(device):
    assert android.pick(None) == ("emulator-5599", "framewright-test") == android.pick("framewright-test")
    with pytest.raises(UserError, match="Pixel"):
        android.pick("Pixel 9")


def test_what_a_flow_did_on_android(tmp_path):
    """Lines as Maestro 2.12 wrote them on a real emulator."""
    f = tmp_path / "flow"
    (f / "takeScreenshot").mkdir(parents=True)
    t = time.mktime((2026, 12, 12, 6, 34, 57, 0, 0, -1))
    done = lambda at, ms, **c: {"command": c, "metadata": {"status": "COMPLETED", "timestamp": round((t + at) * 1000), "duration": ms}}
    b = io.BytesIO()
    Image.new("RGB", (1080, 2400), "white").save(b, "PNG")
    (f / "takeScreenshot" / "pond.png").write_bytes(b.getvalue())
    shot = done(5.0, 100, takeScreenshotCommand={"path": "pond", "label": "The pond"})
    shot["metadata"]["artifacts"] = [{"type": "TAKE_SCREENSHOT", "path": "takeScreenshot/pond.png"}]
    (f / "commands.json").write_text(json.dumps([done(0.8, 3726, tapOnElement={"selector": {"textRegex": "Play pond 1"}, "label": "play"}), done(4.6, 555, tapOnPointV2Command={"point": "50%,41%"}), shot]))
    (tmp_path / "maestro.log").write_text(textwrap.dedent("""\
        06:34:58.096 [ INFO] maestro.Maestro.tap-HgV9Ck0: Tapping on element:  UiElement(treeNode=TreeNode(attributes={text=Play pond 1, clickable=true, bounds=[147,1703][934,1868], enabled=true}), bounds=Bounds(x=147, y=1703))
        06:34:59.500 [ INFO] maestro.Maestro.tap-HgV9Ck0: Tap aimed via settled hierarchy
        06:34:59.502 [ INFO] maestro.Maestro.hierarchyBasedTap-ogj28Uc: Tapping at (540, 1785) using hierarchy based logic for wait
        06:35:01.578 [ INFO] maestro.Maestro.hierarchyBasedTap-ogj28Uc: Tapping at (540, 984) using hierarchy based logic for wait
        """))  # fmt: skip
    did = [q for q in ios.read_commands(tmp_path, 1.0, (1080, 2400)) if q["do"] == "tap"]
    assert [(q["x"], q["y"]) for q in did] == [(0.5, 0.7438), (0.5, 0.41)] and did[0]["box"] == [0.1361, 0.7096, 0.8648, 0.7783]
    assert abs(did[0]["t"] - (t + 2.552)) < 0.01
    android.on_the_picture(did, [t + 1.0, t + 2.7, t + 4.60, t + 4.62])
    assert abs(did[0]["t"] - (t + 2.67)) < 1e-6 and abs(did[1]["t"] - (t + 4.628)) < 0.01  # the second time something was moving already
    got = ios.shots_of(tmp_path)
    assert [(q.label, q.size) for q in got] == [("The pond", (1080, 2400))]


def test_times_in_the_file_of_both_versions():
    new = b"xx#VV1NSC0PET1ME2#" + struct.pack("<IqI2Q", 2, 5_000_000_000, 2, 1_000_000_000, 1_500_000_000) + b"yy"
    old = b"xx#VV1NSC0PET1ME!#" + struct.pack("<I2Q", 2, 1_000_000, 1_500_000)
    assert android.stamps(new) == [6.0, 6.5] and android.stamps(old, 5.0) == [6.0, 6.5] and android.stamps(b"nothing") == []


def test_fingers_and_swipes():
    lines = [(1000.0 + 0.02 * (k % 3), q) for k, q in enumerate([*events(10.0, 0.25, 0.5), *events(11.0, 0.5, 0.9)])]
    lines.insert(9, (1000.0, "[      11.050000] /dev/input/event1: EV_ABS       ABS_MT_POSITION_Y    00001000"))
    lines.insert(10, (1000.0, "[      11.050000] /dev/input/event1: EV_SYN       SYN_REPORT           00000000"))
    lines.insert(9, (1000.0, "[      11.000000] /dev/input/event1: EV_SYN       SYN_REPORT           00000000"))
    got = android.touches(lines, android.ranges(GETEVENT))
    assert [q["do"] for q in got] == ["tap", "scroll"] and got[0]["x"] == 0.25
