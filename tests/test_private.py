"""A private value that a page or an app shows again must not get into any file, log or reply, whichever way it was recorded: web film, web
stills, iOS and Android. For the two phones, stand-ins for simctl, adb and Maestro give recorded answers."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from framewright.capture import ios, log, run, secrets, stills, web
from framewright.capture.log import Film, Shot
from framewright.capture.steps import parse
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg
from record_help import serve
from test_android import FAKE, GETEVENT, SCREEN

SECRET = "kiln-4711"


@pytest.fixture(scope="module")
def site():
    yield from (u.replace("demo.html", "app.html") for u in serve())


@pytest.fixture(autouse=True)
def value(monkeypatch):
    monkeypatch.setenv("MAESTRO_KEY", SECRET)


def call(engine, tool, args):
    from framewright.server.tools import call as c

    return c(engine, tool, args)


def nowhere(engine, p, *said):
    """Neither the value nor its first letters, in no file of the project, no reply and no job."""
    folder = engine.store(p).folder
    texts = {str(f): f.read_bytes() for f in folder.rglob("*") if f.is_file()} | {f"name {f}": str(f.relative_to(folder)).encode() for f in folder.rglob("*")}
    texts |= {f"reply {i}": str(q).encode() for i, q in enumerate(said)} | {"jobs": str([vars(j) for j in engine.jobs.values()]).encode()}
    assert any(k.endswith("taps.json") for k in texts)
    return [k for k, b in texts.items() if b"kiln" in b.lower() and not k.endswith((".png", ".mp4"))]


TYPE = [{"do": "type", "on": {"selector": "#key"}, "secret": "MAESTRO_KEY"}]


def test_a_web_film_with_a_still_in_it(engine, site):
    p = call(engine, "project_create", {"name": "keys film", "format": "9:16", "fps": 30}).data["project"]
    steps = [{"do": "open", "url": site + "?keys"}, *TYPE, {"do": "tap", "on": "Save"}, {"do": "shot", "label": "saved"}, {"do": "tap", "on": {"selector": "#copy"}, "label": "copy"}]
    r = call(engine, "record", {"project": p, "what": "web", "steps": steps, "options": {"size": "402x874@1", "pace": "quick"}})
    assert nowhere(engine, p, r.data) == []
    st = engine.store(p)
    had = log.load(st.folder, log.shots(st.doc, "saved")[0].id)
    labels = [b["label"] for b in had["boxes"]]
    assert "Your key is [hidden]" in labels and "Copy [hidden]" in labels and "[hidden]" in labels  # in capitals on the page
    assert next(q for q in labels if q.startswith("Keep this")).endswith("again: [hidden") and max(map(len, labels)) <= 80  # cut after cleaning
    assert log.load(st.folder, r.data["asset"])["clicks"][-1]["name"] == "Copy [hidden]"
    notes = " ".join(r.data["notes"])
    assert "shows the value of MAESTRO_KEY as readable text while it is filmed" in notes and 'still "saved" shows the value of MAESTRO_KEY as readable text' in notes


def test_web_stills_and_what_was_typed_is_dots(engine, site):
    p = call(engine, "project_create", {"name": "keys stills", "format": "9:16", "fps": 30}).data["project"]
    steps = [{"do": "open", "url": site + "?keys"}, *TYPE, {"do": "shot", "label": "typed"}, {"do": "tap", "on": "Save"}, {"do": "shot", "label": "saved"}]
    r = call(engine, "record", {"project": p, "what": "stills", "steps": steps, "options": {"sizes": ["402x874@1"]}})
    assert nowhere(engine, p, r.data) == []
    notes = " ".join(r.data["notes"])
    assert 'still "saved" shows the value of MAESTRO_KEY' in notes and '"typed"' not in notes


def test_dots_do_not_depend_on_the_letters(site, tmp_path, monkeypatch):
    """Two values of the same length give the same picture, so nothing of them is in it."""
    pictures = []
    for v in ("WWWWWWWW", "iiiiiiii"):
        monkeypatch.setenv("MAESTRO_KEY", v)
        got: list[Film] = []
        steps = [{"do": "open", "url": site + "?keys&mute"}, *TYPE, {"do": "shot", "label": "typed"}]
        stills.take([("", parse(steps), web.Look(size="402x874@2", calm=True))], tmp_path, lambda f, m: None, lambda: False, lambda i, film, got=got: got.append(film))
        assert got[0].notes == [] and got[0].failed is None
        (tmp_path / "a.png").write_bytes(got[0].shots[0].png)
        pictures.append(np.asarray(Image.open(tmp_path / "a.png").convert("RGB")))
    assert np.array_equal(*pictures)


def test_a_step_that_fails_keeps_no_picture_of_the_value(engine, site):
    p = call(engine, "project_create", {"name": "keys stop", "format": "9:16", "fps": 30}).data["project"]
    steps = [{"do": "open", "url": site + "?keys"}, *TYPE, {"do": "tap", "on": "Save"}, {"do": "tap", "on": "Gone", "timeout": 0.3}]
    with pytest.raises(UserError) as e:
        call(engine, "record", {"project": p, "what": "stills", "steps": [*steps, {"do": "shot"}], "options": {"sizes": ["402x874@1"]}})
    assert "No picture was kept" in str(e.value) and "MAESTRO_KEY" in str(e.value) and "kiln" not in str(e.value).lower()
    assert not list(engine.store(p).folder.rglob("stopped*"))


# ---------------------------------------------------------------- phones

MAESTRO = r'''#!{python}
import json, os, shutil, sys, time
from datetime import datetime
from pathlib import Path
home = Path({home!r}); out = Path(sys.argv[sys.argv.index("--test-output-dir") + 1]) / "flow"; key = os.environ["MAESTRO_KEY"]
(out / "takeScreenshot").mkdir(parents=True); shutil.copy(home / "screen.png", out / "takeScreenshot" / "key.png")
t = time.time(); time.sleep(1.2)
if (home / "stop").exists():
    bad = {{"command": {{"assertConditionCommand": {{"condition": {{"visible": {{"textRegex": key}}}}}}}}, "metadata": {{"status": "FAILED", "timestamp": round(t * 1000), "duration": 100, "error": {{"message": f"{{key}} is not visible"}}}}}}
    (out / "commands.json").write_text(json.dumps([bad])); print("FAILED", key); sys.exit(1)
done = lambda at, ms, **c: {{"command": c, "metadata": {{"status": "COMPLETED", "timestamp": round((t + at) * 1000), "duration": ms}}}}
(out / "commands.json").write_text(json.dumps([done(0.1, 500, tapOnElement={{"selector": {{"textRegex": "Copy " + key}}}}), done(0.7, 100, inputTextCommand={{"text": key}}), done(0.9, 100, takeScreenshotCommand={{"path": "key"}})]))
at = datetime.fromtimestamp(t + 0.3).strftime("%H:%M:%S.%f")[:12]
(out.parent / "maestro.log").write_text(f"{{at}} [ INFO] maestro.Maestro.hierarchyBasedTap: Tapping at (30, 60) using hierarchy based logic for wait\n{{at}} [ INFO] typed {{key}}\n")
'''
XCRUN = r'''#!{python}
import json, shutil, signal, sys, time
from pathlib import Path
home = Path({home!r}); a = sys.argv[2:]
with (home / "said.jsonl").open("a") as f: f.write(json.dumps(a) + "\n")
if a[:2] == ["list", "devices"]: print(json.dumps({{"devices": {{"iOS": [{{"udid": "U1", "name": "framewright-test", "state": "Booted", "isAvailable": True}}]}}}}))
elif a[0] == "status_bar" and a[2] == "list": print("Current Status Bar Overrides:")
elif a[0] == "ui" and len(a) == 3: print("light")
elif a[2:3] == ["enumerate"]: print("Display class: 0\n Preferred UI Scale: 1")
elif a[2:3] == ["screenshot"]: shutil.copy(home / "screen.png", a[-1])
elif a[2:3] == ["recordVideo"]:
    def end(*_): shutil.copy(home / "base.mp4", a[-1]); sys.exit()
    signal.signal(signal.SIGINT, end); print("Recording started", flush=True); time.sleep(30)
'''


@pytest.fixture
def phones(tmp_path, monkeypatch):
    home = tmp_path / "device"
    (home / "platform-tools").mkdir(parents=True)
    (home / ".maestro" / "bin").mkdir(parents=True)
    for f, text in (("platform-tools/adb", FAKE), (".maestro/bin/maestro", MAESTRO), ("bin/xcrun", XCRUN)):
        (home / f).parent.mkdir(exist_ok=True)
        (home / f).write_text(text.format(python=sys.executable, home=str(home)))
        (home / f).chmod(0o755)
    monkeypatch.setenv("ANDROID_HOME", str(home))
    monkeypatch.setenv("PATH", f"{home / 'bin'}:/usr/bin:/bin:/opt/homebrew/bin")
    subprocess.run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=s=300x600:r=30:d=4", "-pix_fmt", "yuv420p", str(home / "base.mp4")], check=True)
    (home / "times.json").write_text(json.dumps([i / 30 for i in range(120)]))
    (home / "getevent.txt").write_text(GETEVENT)
    (home / "events.json").write_text("[]")
    (home / "screen.xml").write_text(SCREEN.replace('text="Name"', f'text="Key {SECRET}"'))
    im = Image.new("RGB", (900, 600), "white")
    ImageDraw.Draw(im).text((40, 250), f"Your key is {SECRET}", fill="black", font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 64))
    im.save(home / "screen.png")
    (home / "flow.yaml").write_text("appId: ro.test.app\n---\n- tapOn: Copy\n- takeScreenshot: key\n")
    monkeypatch.setattr(ios.Path, "expanduser", lambda self, real=ios.Path.expanduser: home / str(self)[2:] if str(self).startswith("~/.maestro") else real(self))
    monkeypatch.setattr(ios, "java17", lambda: "/none")
    monkeypatch.setattr(ios, "words", lambda png: [{"label": "Your key is KlLN - 4711", "box": [0.1, 0.4, 0.8, 0.5], "kind": "text"}])  # as a picture is read: wrong letters, wrong spaces
    return home


@pytest.mark.parametrize("on", ["ios", "android"])
def test_phones(engine, phones, on):
    p = call(engine, "project_create", {"name": f"keys {on}", "format": "9:16", "fps": 30}).data["project"]
    film = call(engine, "record", {"project": p, "what": on, "steps": str(phones / "flow.yaml"), "options": {"secrets": ["MAESTRO_KEY"], "fps": 30}})
    flow = call(engine, "record", {"project": p, "what": "stills", "steps": str(phones / "flow.yaml"), "options": {"on": on, "secrets": ["MAESTRO_KEY"], "themes": ["dark"], "locales": ["ro-RO"]}})
    now = call(engine, "record", {"project": p, "what": "stills", "name": "now", "options": {"on": on, "secrets": ["MAESTRO_KEY"]}})
    assert nowhere(engine, p, film.data, flow.data, now.data) == []
    assert film.data["taps"][0]["label"] == "Copy [hidden]" and len(film.data["shots"]) == len(flow.data["shots"]) == len(now.data["shots"]) == 1
    for r, name in ((film, "key"), (flow, "key"), (now, "screen")):
        assert any(f'still "{name}" shows the value of MAESTRO_KEY' in n for n in r.data["notes"]), r.data["notes"]
    assert any("only checked on stills" in n for n in film.data["notes"])
    assert any("not been tried" in n for n in now.data["notes"]) and any("not been tried" in n for n in film.data["notes"]) == (on == "android")
    (phones / "stop").touch()
    with pytest.raises(UserError) as e:
        call(engine, "record", {"project": p, "what": on, "steps": str(phones / "flow.yaml"), "options": {"secrets": ["MAESTRO_KEY"]}})
    assert "No picture was kept" in str(e.value) and "[hidden] is not visible" in str(e.value) and nowhere(engine, p, str(e.value)) == []
    if on == "ios":
        said = [json.loads(q) for q in (phones / "said.jsonl").read_text().splitlines()]
        assert sum(q[:3] == ["status_bar", "U1", "override"] for q in said) == sum(q[:3] == ["status_bar", "U1", "clear"] for q in said) == 4
        assert ["ui", "U1", "appearance", "dark"] in said and ["ui", "U1", "appearance", "light"] in said and not any(q[0] == "shutdown" for q in said)


@pytest.mark.parametrize("on", ["ios", "android"])
@pytest.mark.parametrize("when", ["while it films", "in between", "afterwards"])
def test_a_cancelled_take_leaves_nothing(phones, tmp_path, on, when):
    from framewright.ai.registry import Cancelled
    from framewright.capture import android

    if (on, when) == ("ios", "in between"):
        pytest.skip("a simulator writes straight to this Mac")
    folder, began = tmp_path / "take", time.time()
    folder.mkdir()

    def tell(f, m):
        if (when == "afterwards" and "reading" in m) or (when == "in between" and "fetching" in m):
            raise Cancelled

    with pytest.raises(Cancelled):
        (ios if on == "ios" else android).record(folder / "video.mp4", tell, lambda: when == "while it films" and time.time() - began > 1.5, seconds=20.0 if when == "while it films" else 2.0, fps=30)
    assert list(folder.iterdir()) == []
    if on == "android":
        said = [" ".join(json.loads(q)) for q in (phones / "said.jsonl").read_text().splitlines()]
        assert any("rm -f /data/local/tmp/framewright-" in q for q in said)


def test_only_what_passed_the_exit_is_saved():
    raw = Film({"clicks": [{"name": "x" * 78 + SECRET}]}, 1.0, (2, 2), notes=[f"saw {SECRET.upper()}"], shots=[Shot(f"at {SECRET}", b"", (1, 1), [{"label": f"k {SECRET}", "box": [0, 0, 1, 1]}], 1.0)], failed=SECRET)
    with pytest.raises(RuntimeError):
        run._checked(raw)
    film = log.leave({"K": SECRET}, lambda: raw)
    assert run._checked(film) is film and "kiln" not in str(film).lower() and film.shots[0].label == "at [hidden]" and film.failed == "[hidden]"
    with pytest.raises(UserError) as e:
        log.leave({"K": SECRET}, lambda: (_ for _ in ()).throw(UserError(f"no {SECRET}", f"see {SECRET}")))
    assert "kiln" not in str(e.value)


def test_values_are_found_as_people_and_pictures_show_them():
    hide = lambda s: secrets.scrub(s, [SECRET, "abc"])
    assert hide("KILN-4711, kiln -\n4711. k1ln–47ll!") == "[hidden], [hidden]. [hidden]!" and hide("Kiln 471") == "Kiln 471"
    assert hide("abc ABC") == "[hidden] ABC"  # three letters: only as they are, or half the page would go
    assert secrets.found(["no", "a Kiln-4711"], {"A": SECRET, "B": "other"}) == ["A"]


def test_a_value_in_a_picture_is_read(tmp_path):
    im = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(im).text((40, 60), f"Your key is {SECRET}", fill="black", font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 64))
    im.save(tmp_path / "a.png")
    got = ios.words((tmp_path / "a.png").read_bytes())
    if not got:
        pytest.skip("the reading helper is not built on this Mac")
    assert secrets.found([q["label"] for q in got], {"K": SECRET}) == ["K"]


def test_an_error_nobody_expected_is_cleaned_too():
    import traceback

    value = "-".join(("kiln", "4711"))  # a traceback shows lines of this file too

    def wrapped():
        try:
            raise KeyError(f"typed {value} into the page")
        except KeyError as e:
            raise RuntimeError("the driver went away") from e

    for work in (lambda: int(value), wrapped):
        with pytest.raises(UserError, match="The recording stopped") as e:
            log.leave({"PASS": value}, work)
        assert value not in "".join(traceback.format_exception(e.value))
    with pytest.raises(ZeroDivisionError):  # nothing private in it: left as it is, so that the cause can be found
        log.leave({"PASS": value}, lambda: 1 / 0)
