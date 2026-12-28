"""Dead time in screen recordings: found by what happens on screen, sped up or cut, never in speech and never around a click."""

from __future__ import annotations

import json
import subprocess
from itertools import pairwise

import numpy as np
import pytest

from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg, projects_dir
from framewright.core.retime import clip_time, source_time, speed_at

W, H, FPS, LONG = 960, 540, 30, 34
CLICKS = (2.0, 18.0)
WAIT, PAGE, TYPE, SCROLL = (2.3, 9.0), 9.0, (18.5, 24.5), (26.0, 28.5)
TEXT = "the quick brown fox jumps over a lazy dog"


def frame(t: float) -> np.ndarray:
    """A small app: a button, a spinner while it loads, a page with rows, a field that is typed into, then a scroll."""
    import cv2

    im = np.full((H, W, 3), 245, np.uint8)
    n = round(t * FPS)
    # frame number in the corner, too faint for the eye and for the detector
    for b in range(11):
        im[0:8, b * 16 : b * 16 + 16] = 245 + (8 if (n >> b) & 1 else 0)
    if t < PAGE:
        cv2.rectangle(im, (380, 240), (580, 300), (60, 60, 200) if t < CLICKS[0] else (170, 170, 170), -1)
        if WAIT[0] <= t:
            a = t * 360
            cv2.ellipse(im, (480, 380), (18, 18), a, 0, 270, (90, 90, 90), 4)
        return im
    slid = int(np.clip((t - SCROLL[0]) / (SCROLL[1] - SCROLL[0]), 0, 1) * 500)
    page = np.full((H + 600, W, 3), 245, np.uint8)
    for r in range(18):
        y = 120 + r * 60
        cv2.rectangle(page, (80, y), (880, y + 44), (225 - r * 5, 235, 200 + r * 3), -1)
        cv2.putText(page, f"Row {r} item {r * 37 % 91}", (100, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.rectangle(page, (80, 40), (880, 90), (255, 255, 255), -1)
    k = int(np.clip((t - TYPE[0]) / (TYPE[1] - TYPE[0]), 0, 1) * len(TEXT))
    cv2.putText(page, TEXT[:k], (95, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    im[8:] = page[slid + 8 : slid + H]
    return im


def number(a: np.ndarray) -> int:
    return sum(int(a[1:7, b * 16 + 3 : b * 16 + 13, 1].mean() > 249) << b for b in range(11))


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    f = tmp_path_factory.mktemp("rec") / "app.mov"
    p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "6", "-preset", "veryfast", "-pix_fmt", "yuv444p", str(f)], stdin=subprocess.PIPE)
    for i in range(LONG * FPS):
        p.stdin.write(frame(i / FPS).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return str(f)


@pytest.fixture
def app(run, recording):
    p = run("project_create", name="app", format=f"{W}x{H}", fps=FPS).data["project"]
    a = run("media_import", project=p, paths=[recording]).data["assets"][0].split()[0]
    c = run("edit", project=p, ops=[{"op": "add", "asset": a}]).data["results"]["clip"]
    return p, a, c


def look(run, p, a):
    return run("media_tool", project=p, tool="screen_activity", asset=a, wait=200).data


def note(p, a, tool, data):
    f = projects_dir() / p / "analysis" / a / f"{tool}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))


def clip(engine, p, c):
    return engine.store(p).doc.seq().find(c)[1]


def test_it_asks_for_the_analysis_first(run, app):
    with pytest.raises(UserError, match="not known yet") as e:
        run("edit", project=app[0], ops=[{"op": "speed_dead_time"}])
    assert "screen_activity" in e.value.hint


def test_the_kinds_are_told_apart(run, app):
    p, a, _ = app
    got = look(run, p, a)["stretches"]
    of = {k: [(s["t0"], s["t1"]) for s in got if s["kind"] == k] for k in ("still", "wait", "type", "scroll")}
    for kind, want in (("wait", WAIT), ("type", TYPE), ("scroll", SCROLL)):
        assert len(of[kind]) == 1, (kind, got)
        assert of[kind][0] == pytest.approx(want, abs=0.3), (kind, got)
    assert any(abs(s[0] - PAGE) < 0.2 and s[1] > 17.8 for s in of["still"])


def test_only_dead_time_runs_faster_and_the_rest_is_frame_exact(run, engine, app):
    p, a, c = app
    look(run, p, a)
    note(p, a, "taps", {"pointer": "touch", "size": [W, H], "clicks": [{"t": t, "x": 0.5, "y": 0.5} for t in CLICKS], "actions": []})
    r = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data
    out, n = r["results"], clip(engine, p, c)
    assert out["clicks_protected"] == 2 and "note" not in out
    assert out["saved_seconds"] == pytest.approx(LONG - r["duration"], abs=0.02) and out["saved_seconds"] > 14
    by = {}
    for q in out["changed"]:
        by.setdefault(q["kind"], []).append(q)
        limit = {"still": 8, "wait": 8, "type": 4, "scroll": 2.5}[q["kind"]]
        assert q["was"] / q["now"] <= limit + 0.01 and q["now"] >= 0.3 - 1e-6
    assert set(by) == {"still", "wait", "type", "scroll"}
    # normal speed around both clicks and after the page appeared
    for t in (*np.arange(CLICKS[0] - 0.75, CLICKS[0] + 0.45, 0.1), *np.arange(CLICKS[1] - 0.75, CLICKS[1] + 0.45, 0.1), *np.arange(PAGE - 0.3, PAGE + 1.3, 0.1)):
        assert speed_at(n, clip_time(n, float(t))) == pytest.approx(1, abs=0.01), t
    # the rendered frames are the source frames the time map promises
    d = engine.store(p).doc
    ts = [k / FPS for k in range(3, round(n.duration * FPS) - 3, 7)]
    seen = [number(f) for f in engine.frames(d, None, ts, W)]
    want = [source_time(n, t, LONG, 1 / FPS) * FPS for t in ts]
    assert max(abs(s - w) for s, w in zip(seen, want)) <= 1.0
    # a second run finds nothing left to do
    again = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data["results"]
    assert again["saved_seconds"] == 0 and again["changed"] == []


def test_without_a_click_log_it_says_so_and_protects_what_changes(run, engine, app):
    p, a, c = app
    look(run, p, a)
    out = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data["results"]
    n = clip(engine, p, c)
    assert "No click log" in out["note"]
    for t in (CLICKS[0] - 0.3, CLICKS[0] + 0.1, PAGE - 0.2, PAGE + 0.5):
        assert speed_at(n, clip_time(n, t)) == pytest.approx(1, abs=0.01), t


def test_a_click_nobody_sees_is_protected_too(run, engine, app):
    """A click at 13 s that changes nothing on screen, only known from the pointer analysis."""
    p, a, c = app
    look(run, p, a)
    note(p, a, "detect_cursor", {"clicks": [{"t": 13.0, "x": 0.2, "y": 0.2, "changed": 0.01}]})
    out = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data["results"]
    n = clip(engine, p, c)
    assert out["clicks_protected"] == 1 and "inferred" in out["clicks_from"]
    assert speed_at(n, clip_time(n, 13.0)) == pytest.approx(1, abs=0.01) and speed_at(n, clip_time(n, 11.5)) > 4


def test_cut_takes_the_quiet_parts_out(run, engine, app):
    p, a, _ = app
    look(run, p, a)
    note(p, a, "taps", {"clicks": [{"t": t, "x": 0.5, "y": 0.5} for t in CLICKS]})  # nothing on screen shows the second one
    slow = run("edit", project=p, ops=[{"op": "speed_dead_time", "max_speed": 4}], dry_run=True).data["results"]
    out = run("edit", project=p, ops=[{"op": "speed_dead_time", "mode": "cut"}]).data["results"]
    d = engine.store(p).doc
    cs = d.seq().tracks[0].clips
    assert out["saved_seconds"] > slow["saved_seconds"] and len(cs) == 1 + sum(q["speed"] == "cut" for q in out["changed"])
    assert all(abs(x.end - y.start) < 1e-4 for x, y in pairwise(cs)) and d.seq().end() == pytest.approx(LONG - out["saved_seconds"], abs=0.05)
    assert {q["speed"] for q in out["changed"] if q["kind"] in ("still", "wait")} == {"cut"} and all(q["speed"] != "cut" for q in out["changed"] if q["kind"] in ("type", "scroll"))
    shown = [number(f) for f in engine.frames(d, None, [k / 10 for k in range(int(d.seq().end() * 10))], W)]
    assert shown == sorted(shown)
    for t, near in ((CLICKS[0], 2), (CLICKS[1], 2), (PAGE + 0.2, 2), (20, 7), (27, 5)):  # frames apart: nothing that matters is gone
        assert min(abs(s - t * FPS) for s in shown) <= near, t


def test_only_the_asked_kinds(run, engine, app):
    p, a, _ = app
    look(run, p, a)
    out = run("edit", project=p, ops=[{"op": "speed_dead_time", "kinds": ["wait"], "max_speed": 5}]).data["results"]
    assert [q["kind"] for q in out["changed"]] == ["wait"] and out["changed"][0]["speed"].startswith(("4.", "5."))


@pytest.fixture(scope="module")
def voice(tmp_path_factory):
    """Bursts of a tone where a transcript says there are words: 4-6 s, 12-14.5 s and 20-22 s."""
    import soundfile as sf

    t = np.arange(LONG * 48000) / 48000
    x = sum(((t >= a) & (t < b)) * 0.3 * np.sin(2 * np.pi * f * t) for a, b, f in ((4, 6, 500), (12, 14.5, 800), (20, 22, 1200)))
    f = tmp_path_factory.mktemp("voice") / "voice.wav"
    sf.write(f, np.stack([x, x], 1).astype(np.float32), 48000)
    return str(f)


def test_never_inside_speech_and_the_voice_stays_with_its_picture(run, engine, app, voice):
    from framewright.audio.engine import AudioEngine
    from framewright.core import transcript as tx

    p, a, c = app
    look(run, p, a)
    v = run("media_import", project=p, paths=[voice], tags=["voice"]).data["assets"][0].split()[0]
    said = [(4, 6), (12, 14.5), (20, 22)]
    tx.save(engine.store(p).doc, v, {"lang": "en", "words": [{"t0": s + k * 0.5, "t1": s + k * 0.5 + 0.45, "text": f"w{k}"} for s, e in said for k in range(int((e - s) * 2))]})
    run("edit", project=p, ops=[{"op": "add", "asset": v, "at": 0}, {"op": "add", "text": "Now", "at": 12.5, "duration": 2, "size": 40}, {"op": "marker", "at": 20.5, "name": "here"}, {"op": "set_sequence", "loudness": None}])
    out = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data["results"]
    d = engine.store(p).doc
    n, seq = clip(engine, p, c), d.seq()
    assert out["saved_seconds"] > 5 and out["left_for_speech_seconds"] > 2
    for s, e in said:
        for t in np.arange(s, e, 0.25):
            assert speed_at(n, clip_time(n, float(t))) == pytest.approx(1, abs=0.01), t
    # each burst is heard whole, exactly while the picture it was recorded with is shown
    mix = np.abs(AudioEngine(d).mix(seq).master).max(1)
    on = mix.reshape(-1, 480)[:, :].max(1) > 0.05 if len(mix) % 480 == 0 else mix[: len(mix) // 480 * 480].reshape(-1, 480).max(1) > 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]]))) / 100
    assert len(edges) == 6, edges
    for (s, e), (x, y) in zip(said, edges.reshape(3, 2)):
        assert x == pytest.approx(clip_time(n, s), abs=0.05) and y == pytest.approx(clip_time(n, e), abs=0.05)
    title = next(q for t in seq.tracks for q in t.clips if q.kind == "text")
    assert title.start == pytest.approx(clip_time(n, 12.5), abs=0.04) and title.duration == pytest.approx(2, abs=0.04)
    assert seq.markers[0].t == pytest.approx(clip_time(n, 20.5), abs=0.04)


def test_a_voice_without_a_transcript_is_heard_too(run, engine, app, tmp_path):
    """Somebody talks from 11 s on, and only the sound says so."""
    p, a, c = app
    look(run, p, a)
    f = tmp_path / "say.wav"
    subprocess.run(["say", "-o", str(f), "--data-format=LEI16@22050", "Now the list is here, and every row can be opened."], check=True)
    v = run("media_import", project=p, paths=[str(f)]).data["assets"][0].split()[0]
    snd = run("edit", project=p, ops=[{"op": "add_track", "type": "audio", "id": "vo", "bus": "dialogue"}, {"op": "add", "asset": v, "track": "vo", "at": 11}]).data["results"][1]
    run("edit", project=p, ops=[{"op": "speed_dead_time"}])
    n = clip(engine, p, c)
    for t in np.arange(11.1, snd["end"] - 0.3, 0.2):
        assert speed_at(n, clip_time(n, float(t))) == pytest.approx(1, abs=0.01), t
    assert speed_at(n, clip_time(n, 16.5)) > 2 and snd["end"] < 15.5


def test_a_recording_with_its_own_sound_keeps_a_clean_voice(run, engine, tmp_path, recording, voice):
    from framewright.core import transcript as tx

    f = tmp_path / "talk.mov"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", recording, "-i", voice, "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest", str(f)], check=True)
    p = run("project_create", name="talk", format=f"{W}x{H}", fps=FPS).data["project"]
    a = run("media_import", project=p, paths=[str(f)]).data["assets"][0].split()[0]
    c = run("edit", project=p, ops=[{"op": "add", "asset": a}]).data["results"]["clip"]
    look(run, p, a)
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": [{"t0": 4.0, "t1": 6.0, "text": "one"}, {"t0": 12.0, "t1": 14.5, "text": "two"}, {"t0": 20.0, "t1": 22.0, "text": "three"}]})
    out = run("edit", project=p, ops=[{"op": "speed_dead_time"}]).data["results"]
    seq = engine.store(p).doc.seq()
    n = seq.find(c)[1]
    snd = [q for t in seq.tracks if t.type == "audio" for q in t.clips]
    assert n.audio.mute and len(snd) > 1 and out["sound"] and all(q.retime.speed == 1 and not q.retime.ramp for q in snd)
    words = tx.timeline_words(engine.store(p).doc, seq)
    assert [w.text for w in words] == ["one", "two", "three"]
    for w, s in zip(words, (4.0, 12.0, 20.0)):
        assert w.t0 == pytest.approx(clip_time(n, s), abs=0.05)


def test_the_pointer_still_lands_on_the_click_after_it(run, engine, app):
    """screen_polish works on the shortened recording, because it is still one clip."""
    p, a, c = app
    look(run, p, a)
    note(p, a, "detect_cursor", {"clicks": [{"t": 18.0, "x": 0.25, "y": 0.4}]})
    with engine.store(p).edit("track") as doc:
        t = [round(k / 10, 2) for k in range(LONG * 10)]
        doc.tracks_data["mt_x"] = {"name": "app pointer", "asset": a, "kind": "point", "ref_t": 0, "t": t, "x": [min(0.25, 0.01 * k) if k < 170 else 0.25 for k in range(len(t))], "y": [0.4] * len(t), "scale": [1.0] * len(t), "rotation": [0.0] * len(t)}
    run("edit", project=p, ops=[{"op": "speed_dead_time"}, {"op": "screen_polish", "zoom": 1, "rings": True}])
    d = engine.store(p).doc
    ring = next(q for t2 in d.seq().tracks for q in t2.clips if q.name == "Click")
    at = clip_time(d.seq().find(c)[1], 18.0)
    assert at < 14 and ring.start == pytest.approx(at - 0.03, abs=0.05)
    ptr = next(q.id for t2 in d.seq().tracks for q in t2.clips if q.name == "Pointer")
    f = engine.frames(d, None, [at], W, {ptr}, transparent=True)[0]
    ys, xs = np.nonzero(f[..., 3] > 200)
    assert xs.min() == pytest.approx(0.25 * W, abs=5) and ys.min() == pytest.approx(0.4 * H, abs=5)
