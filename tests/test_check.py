"""What check says about pace, broken edits and small text, and that it is silent about healthy ones."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import make_video, read_barcode

from framewright.core import transcript as tx
from framewright.server import pace

ROOT = Path(__file__).resolve().parents[1]
MOVE = {"x": {"from": 40, "to": 140, "ease": "linear"}}


@pytest.fixture
def short(run, engine, request, tmp_path):
    """A small vertical video with helpers."""
    p = run("project_create", name=request.node.name[:40], format="180x320", fps=30).data["project"]
    st = engine.store(p)

    class Short:
        project, store = p, st

        def edit(self, *ops):
            return run("edit", project=p, ops=list(ops)).data

        def check(self, **k):
            r = run("check", project=p, **k).data
            self.facts = r["facts"]
            return r["issues"]

        def said(self, **k):
            return " | ".join(f"{i['level']} {i.get('at', '')} {i['what']}" for i in self.check(**k))

        def voice(self, name, words, long=None):
            long = long or words[-1][1] + 0.1
            t = np.arange(int(48000 * long)) / 48000
            on = sum((t >= a) & (t < b) for a, b, _ in words)
            sf.write(tmp_path / f"{name}.wav", 0.2 * np.sin(t * 2 * np.pi * 220) * on, 48000)
            a = run("media_import", project=p, paths=[str(tmp_path / f"{name}.wav")], tags=["voice"]).data["assets"][0].split()[0]
            tx.save(st.doc, a, {"lang": "en", "words": [{"t0": a0, "t1": b0, "text": w} for a0, b0, w in words]})
            return a

    return Short()


def line(text, pace_=0.35, start=0.05):
    return [(round(start + i * pace_, 3), round(start + i * pace_ + pace_ * 0.8, 3), w) for i, w in enumerate(text.split())]


def busy(at, duration, track="v1", n=0):
    """A scene in which something always moves."""
    return [{"op": "add", "color": "#203050" if n % 2 else "#503020", "track": track, "at": at, "duration": duration}, {"op": "add", "shape": "rect", "w": 60, "h": 60, "fill": "#FFFFFF", "track": "v2", "at": at, "duration": duration, "y": 100, **MOVE}]


# --------------------------------------------------------------------------- pace


def test_a_rest_is_found_where_it_is(short):
    short.edit(*busy(0, 2), {"op": "add", "color": "#806040", "track": "v1", "at": 2, "duration": 1.6}, *busy(3.6, 2, n=1))
    said = short.said()
    f = short.facts["pace"]
    assert f["longest_still_s"] == pytest.approx(1.5, abs=0.11) and f["longest_still_at"].startswith("0:02.") and f["frozen_pct"] == pytest.approx(27, abs=4)
    assert "warning 0:02.00 The picture stands still for 1.5s" in said and "Nothing moves in 2" in said and f["first_change_s"] == 0


def test_a_drifting_background_is_nothing_happening(short, engine):
    short.edit({"op": "add", "generator": "plasma", "track": "v1", "at": 0, "duration": 3}, {"op": "add", "text": "Hello", "at": 0, "duration": 3, "size": 40})
    short.check()
    assert short.facts["pace"]["frozen_pct"] == 100
    doc = short.store.doc
    g = pace._gray(engine.frames(doc, "main", [i / 10 for i in range(30)], 180))
    assert np.median(pace._change(g)[0]) > pace.STILL  # measured without a thought it would count as movement
    assert "Nothing moves in this video" in short.said()


def test_first_sound_first_change_and_speech(short):
    v = short.voice("slow", line("one two three four five six seven eight nine.", 0.8))
    short.edit({"op": "add", "color": "#806040", "track": "v1", "at": 0, "duration": 0.8}, *busy(0.8, 7.2), {"op": "add", "asset": v, "at": 0.7})
    said = short.said(platform="tiktok")
    f = short.facts["pace"]
    assert f["first_sound_s"] == pytest.approx(0.75, abs=0.03) and f["first_change_s"] == pytest.approx(0.7, abs=0.11) and f["words_per_second"] == pytest.approx(9 / 8, abs=0.02)
    assert "first sound comes after 0.7" in said and "still picture; viewers decide" in said and "Speech runs at 1.1 words" in said
    fix = next(i["fix"] for i in short.check() if "Speech runs" in i["what"])
    assert "remove_silence" in fix and "speed" in fix


def test_other_formats_get_facts_without_judgement(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "color": "#806040", "track": "v1", "at": 0, "duration": 3}])
    r = run("check", project=p).data
    assert r["facts"]["pace"]["frozen_pct"] == 100 and not [i for i in r["issues"] if "still" in i["what"] or "Nothing moves in" in i["what"]]
    del a


@pytest.mark.parametrize("uneven", [False, True])  # screen recordings of a phone leave frames out while nothing moves
def test_small_copies_show_the_same_frames(run, engine, tmp_path, uneven):
    import subprocess

    from framewright.core.paths import ffmpeg
    from framewright.media.small import lighten

    v = make_video(tmp_path / "v.mov", "30", 9)
    big = tmp_path / "big.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(v), "-vf", ("select='eq(n,0)+mod(n,7)*mod(n,3)'," if uneven else "") + "scale=1280:720:flags=neighbor", *(["-fps_mode", "passthrough"] if uneven else []), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(big)], check=True)
    p = run("project_create", name="small copies", format="1280x720").data["project"]
    a = run("media_import", project=p, paths=[str(big)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_in": 5, "src_out": 8}, {"op": "add", "asset": a, "src_in": 1, "src_out": 3, "speed": 2}, {"op": "add", "asset": a, "src_in": 2.5, "src_out": 4, "reverse": True}])
    doc = engine.store(p).doc
    light = lighten(doc, doc.seq())
    clips = light.seq().tracks[0].clips
    assert all(light.assets[c.asset].path != str(big) for c in clips) and all(c.asset == a for c in doc.seq().tracks[0].clips)
    ts = [i / 30 for i in range(0, round(doc.seq().end() * 30), 7)]
    full, small = ([read_barcode(np.ascontiguousarray(f[..., :3])) for f in engine.frames(d, "main", ts, 320)] for d in (doc, light))
    assert full == small and abs(full[0] - 150) <= 1 and len(set(full)) > 12


# --------------------------------------------------------------------------- broken edits


def test_a_voice_line_that_is_cut_off(short):
    v = short.voice("line", line("Try your own app at our place today."))
    short.edit(*busy(0, 6), {"op": "add", "asset": v, "at": 0.5, "duration": 0.067, "name": "gone"}, {"op": "add", "asset": v, "at": 3, "src_out": 1.4, "name": "half"})
    # every word that "half" says is missing from "gone" alone, so the first is judged on its own
    said = short.said()
    assert "error 0:00.50 A voice line is cut to 0.07s: none of its 8 words" in said
    assert 'warning 0:04.4' in said and 'after "own app" the words "at our place today." are missing' in said.replace("your own app", "own app")
    fix = next(i["fix"] for i in short.check() if "none of its" in i["what"])
    assert "src_in=0.00" in fix and "src_out=2.8" in fix


def test_words_taken_out_on_purpose_are_no_damage(short):
    v = short.voice("line", line("This is um a sentence with um two holes in it. And this is another one."))
    short.edit(*busy(0, 6), {"op": "add", "asset": v, "at": 0.2})
    short.edit({"op": "remove_fillers"}, {"op": "remove_silence", "min_length": 0.3})
    assert not [i for i in short.check() if "missing" in i["what"] or "cut off" in i["what"] or "Leftover" in i["what"]]
    short.edit({"op": "cut_words", "phrase": "And this is another one."})  # ends after a full sentence
    assert not [i for i in short.check() if "missing" in i["what"]]


def test_scraps_of_sound(short):
    short.edit(*busy(0, 3), {"op": "sound", "name": "whoosh_fast", "at": [0.5, 1.5]}, {"op": "sound", "name": "click_soft", "at": 2.5})
    assert "Leftover" not in short.said()  # a click is short by nature
    short.edit({"op": "trim", "clip": "at:1.55,track:fx1", "duration": 0.07})
    assert "warning 0:01.50 Leftover of a sound: 0.07s of SFX whoosh_fast" in short.said()


def test_two_texts_over_each_other(short):
    short.edit(*busy(0, 4), {"op": "add", "text": "39.000 tests\nbackend", "at": 0.5, "duration": 3, "size": 24, "x": 90, "y": 200, "name": "a"}, {"op": "add", "text": "23.225 tests", "at": 1.5, "duration": 2, "size": 24, "x": 90, "y": 222, "name": "b"})
    r = [i for i in short.check() if "printed over each other" in i["what"]]
    assert len(r) == 1 and r[0]["level"] == "warning" and "39.000 tests" in r[0]["what"] and "23.225" in r[0]["what"]
    short.edit({"op": "set", "clip": "b", "y": 250})
    assert "printed over" not in short.said()
    short.edit({"op": "set", "clip": "b", "y": 222}, {"op": "trim", "clip": "a", "end": 1.5})  # one after the other
    assert "printed over" not in short.said()


def test_a_sliver_of_a_shot(short, run):
    pics = [x.split()[0] for x in run("media_import", project=short.project, paths=[str(ROOT / "samples/photo.jpg"), str(ROOT / "samples/photo2.jpg")]).data["assets"]]
    busy = lambda at, d, n=0: [{"op": "add", "asset": pics[n % 2], "track": "v1", "at": at, "duration": d, "fit": "cover", "scale": {"from": 1, "to": 1 + d / 4, "ease": "linear"}}]  # noqa: E731
    short.edit(*busy(0, 2), *busy(2, 0.2, n=1), *busy(2.2, 2))
    assert "warning 0:02.00 A shot of 0.20s between shots of 2.0s and 2.0s" in short.said()
    short.store.undo()
    short.edit(*[o for i in range(10) for o in busy(i * 0.3, 0.3, n=i)])  # a fast montage is meant
    assert "A shot of" not in short.said()


def test_an_empty_moment_between_two_scenes(short):
    card = lambda t, d, s: {"op": "add", "html": f"<div style='padding:10px;font:700 26px Arial;color:#fff'>{s}<br>many words on this card, and more of them</div>", "track": "v2", "at": t, "duration": d}  # noqa: E731
    short.edit({"op": "add", "color": "#403060", "track": "v1", "at": 0, "duration": 4}, card(0, 1.8, "One"), card(2.1, 1.9, "Two"))
    assert "warning 0:01.80 Almost nothing on screen for about 0.3s between two scenes" in short.said()
    short.edit({"op": "trim", "clip": "at:1,track:v2", "end": 2.1})
    assert "Almost nothing" not in short.said()


def test_a_browser_window_that_was_never_painted_is_noticed():
    from framewright.render.html import _unpainted

    assert _unpainted([400, 90000, 91000, 90500]) and _unpainted([90000, 300]) and not _unpainted([88000, 90000, 97000, 90500]) and not _unpainted([400]) and not _unpainted([0, 0, 0, 0])


def test_a_missing_file_does_not_stop_the_check(short, tmp_path, run):
    v = make_video(tmp_path / "gone.mp4", "30", 1)
    a = run("media_import", project=short.project, paths=[str(v)]).data["assets"][0].split()[0]
    short.edit({"op": "add", "asset": a})
    v.unlink()
    said = short.said()
    assert "Media file is gone" in said


def test_a_missing_file_of_another_sequence_is_only_mentioned(run, project, tmp_path):
    p, a, _ = project
    v = make_video(tmp_path / "gone.mp4", "30", 1)
    b = run("media_import", project=p, paths=[str(v)]).data["assets"][0].split()[0]
    run("edit", project=p, ops=[{"op": "add", "asset": a}, {"op": "add_sequence", "name": "other", "id": "other"}])
    run("edit", project=p, sequence="other", ops=[{"op": "add", "asset": b}])
    v.unlink()
    r = run("check", project=p, sequence="main").data
    assert "audio" in r["facts"] and r["verdict"] != "fix errors first"
    assert [q["level"] for q in r["issues"] if "Media file is gone" in q["what"]] == ["info"]
    run("edit", project=p, ops=[{"op": "add", "sequence": "other", "at": 0, "track": "v2"}])
    assert run("check", project=p, sequence="main").data["verdict"] == "fix errors first"  # now it is needed here


def test_a_mark_whose_clip_is_gone_is_found(run, engine, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "rec"}, {"op": "add", "shape": {"shape": "ellipse"}, "at": 1, "duration": 1, "name": "dot", "follow": {"clip": "$0", "point": [0.5, 0.5]}}])
    with engine.store(p).edit("as older versions left it") as doc:
        doc.seq().find(next(c.id for t in doc.seq().tracks for c in t.clips if c.name == "dot"))[1].follow["clip"] = "c_gone"
    assert any("c_gone" in q["what"] for q in run("check", project=p).data["issues"])


def test_a_broken_page_does_not_stop_the_check(short, monkeypatch, engine):
    from framewright.core.errors import UserError

    short.edit(*busy(0, 2), {"op": "add", "text": "Way too long to be read in this time", "at": 0, "duration": 0.4, "size": 12})
    monkeypatch.setattr(pace, "watch", lambda *a: (_ for _ in ()).throw(UserError("The page has an error")))
    said = short.said()
    assert "cannot be rendered: The page has an error" in said and "words on screen" in said


# --------------------------------------------------------------------------- small text in recordings


@pytest.fixture
def screen(run, tmp_path):
    """A recording of a page with 14 px text, 1920 wide."""
    import subprocess

    from PIL import Image, ImageDraw, ImageFont

    from framewright.core.paths import ffmpeg

    if not (ROOT / "bin/fw-vision").exists():
        pytest.skip("needs the Apple vision helper")
    im = Image.new("RGB", (1920, 1080), "#FFFFFF")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    for i in range(16):
        d.text((900 + 300 * (i % 2), 200 + 40 * (i // 2)), f"Order number {1000 + i} is ready", "#222222", font=font)
    im.save(tmp_path / "page.png")
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-loop", "1", "-i", str(tmp_path / "page.png"), "-t", "4", "-r", "30", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp_path / "page.mp4")], check=True)
    p = run("project_create", name="small text", format="1080x1920").data["project"]
    a, photo = (x.split()[0] for x in run("media_import", project=p, paths=[str(tmp_path / "page.mp4"), str(ROOT / "samples/tos_a.mov")]).data["assets"])
    return p, a, photo


def test_a_title_on_the_text_of_a_recording(run, screen, monkeypatch):
    from framewright.server import smalltext

    p, a, _ = screen
    page = [{"text": f"Order number {1000 + i} is ready", "box": [(900 + 300 * (i % 2)) / 1920, (200 + 40 * (i // 2)) / 1080, (1080 + 300 * (i % 2)) / 1920, (216 + 40 * (i // 2)) / 1080]} for i in range(16)]
    monkeypatch.setattr(smalltext, "_lines", lambda doc, asset, t: page)  # the page as it was drawn, without a reader
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "rec"}, {"op": "add", "text": "A big title", "at": 0, "duration": 3, "name": "title", "x": 620, "y": 850, "size": 70}])
    found = lambda: [i for i in run("check", project=p).data["issues"] if "on text of the recording" in i["what"]]  # noqa: E731
    got = found()
    assert len(got) == 1 and got[0]["level"] == "warning" and '"A big title" on "Order number' in got[0]["what"]
    run("edit", project=p, ops=[{"op": "move", "clip": "title", "by": 0.2}, {"op": "set", "clip": "title", "y": 1150}])  # an even part of the page
    assert not found()
    run("edit", project=p, ops=[{"op": "set", "clip": "title", "y": 1600}])  # beside the recording
    assert not found()


def test_text_in_a_recording_that_nobody_can_read(run, screen):
    p, a, film = screen
    run("edit", project=p, ops=[{"op": "add", "asset": a, "name": "rec"}])
    got = [i for i in run("check", project=p).data["issues"] if "Text in the recording" in i["what"]]
    assert len(got) == 1 and got[0]["level"] == "warning"
    px = float(got[0]["what"].split("about ")[1].split(" px")[0])
    assert 8 <= px < 14 and '"op":"zoom"' in got[0]["fix"] and 2 <= float(got[0]["fix"].split('"to":')[1].split(",")[0]) <= 3
    x, y = eval(got[0]["fix"].split('"focus":')[1].split("]")[0] + "]")  # noqa: S307 - our own numbers
    assert 0.45 < x < 0.8 and 0.15 < y < 0.5  # where the text is
    run("edit", project=p, ops=[{"op": "zoom", "clip": "rec", "to": 3.2, "focus": [x, y], "of": "picture", "start": 0}])
    assert not [i for i in run("check", project=p).data["issues"] if "Text in the recording" in i["what"]]
    run("edit", project=p, ops=[{"op": "remove", "clip": "all"}, {"op": "add", "asset": film, "src_out": 3, "fit": "cover"}])
    assert not [i for i in run("check", project=p).data["issues"] if "Text in the recording" in i["what"]]
