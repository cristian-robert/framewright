"""5.1: the right sound comes from the right speaker, in the finished file, at the right loudness."""

from __future__ import annotations

import re
import subprocess

import numpy as np
import pytest

from framewright.audio.surround import CHANNELS, fold_down, place
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.paths import ffmpeg

SR = 48000


def tone(path, hz, seconds=4.0):
    import soundfile as sf

    x = 0.2 * np.sin(2 * np.pi * hz * np.arange(int(SR * seconds)) / SR)
    sf.write(path, np.stack([x, x], 1), SR)
    return str(path)


def decoded(path):
    """All channels as ffmpeg hands them to a player."""
    r = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-f", "f32le", "-ar", str(SR), "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 6)


def level(x, hz):
    """Level of one tone in each channel, dB."""
    t = np.arange(len(x)) / SR
    return {c: 20 * np.log10(abs(2 * np.mean(x[:, i] * np.exp(-2j * np.pi * hz * t))) + 1e-6) for i, c in enumerate(CHANNELS)}


@pytest.fixture
def room(run, tmp_path):
    p = run("project_create", name="room", format="320x180", fps=30).data["project"]
    files = [tone(tmp_path / f"{n}.wav", hz) for n, hz in (("voice", 400), ("music", 1000), ("fx", 2500))]
    ids = [a.split()[0] for a in run("media_import", project=p, paths=files).data["assets"]]
    run("edit", project=p, ops=[
        {"op": "add", "color": "#202020", "at": 0, "duration": 4}, {"op": "add_track", "type": "audio", "id": "vo", "bus": "dialogue"}, {"op": "add_track", "type": "audio", "id": "mu", "bus": "music"},
        {"op": "add_track", "type": "audio", "id": "fx", "bus": "sfx"}, {"op": "add", "asset": ids[0], "track": "vo", "at": 0}, {"op": "add", "asset": ids[1], "track": "mu", "at": 0}, {"op": "add", "asset": ids[2], "track": "fx", "at": 0},
        {"op": "set_track", "track": "fx", "surround": {"x": 1, "y": -1}},
    ])  # fmt: skip
    return p


@pytest.mark.parametrize(("preset", "name"), [("wav_51", "a.wav"), ("surround", "a.mp4")])
def test_each_sound_comes_from_its_place_in_the_file(run, room, tmp_path, preset, name):
    r = run("export", project=room, preset=preset, path=str(tmp_path / name), wait=300).data
    assert "6ch" in r["audio"]
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", r["path"]], capture_output=True, text=True).stderr
    assert "5.1" in info
    x = decoded(r["path"])[SR // 2 : 3 * SR]
    v, m, f = level(x, 400), level(x, 1000), level(x, 2500)
    assert v["FC"] > max(v[c] for c in CHANNELS if c != "FC") + 25  # voice: centre only
    assert abs(m["FL"] - m["FR"]) < 1 and m["FL"] > m["FC"] + 25 and m["FL"] - 12 < m["BL"] < m["FL"] - 4  # music: front, softer behind
    assert f["BR"] > max(f[c] for c in CHANNELS if c != "BR") + 25  # effect: behind on the right


def test_loudness_is_right_by_ffmpegs_own_meter(run, room, tmp_path):
    r = run("export", project=room, preset="wav_51", path=str(tmp_path / "l.wav"), options={"lufs": -23}, wait=300).data
    out = subprocess.run([ffmpeg(), "-hide_banner", "-i", r["path"], "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert float(re.findall(r"I:\s+(-?[\d.]+) LUFS", out)[-1]) == pytest.approx(-23, abs=0.5)


def test_a_sound_can_travel_through_the_room():
    x = np.repeat(np.random.default_rng(0).normal(0, 0.1, (SR * 2, 1)), 2, 1).astype(np.float32)
    y = place(x, {"x": 0, "y": {"kf": [{"t": 0, "v": 1}, {"t": 2, "v": -1, "ease": "linear"}]}}, EvalCtx(dur=2))
    rms = lambda a: float(np.sqrt((a**2).sum(1).mean()))  # noqa: E731
    first, last = y[: SR // 4], y[-SR // 4 :]
    assert rms(first[:, :3]) > 6 * rms(first[:, 4:]) and rms(last[:, 4:]) > 6 * rms(last[:, :3])
    assert rms(first) == pytest.approx(rms(x), rel=0.06) and rms(y[SR : SR + 9000]) == pytest.approx(rms(x), rel=0.06)  # equally loud on the way


def test_stereo_players_still_get_the_voice():
    x = np.repeat(np.random.default_rng(1).normal(0, 0.1, (SR, 1)), 2, 1).astype(np.float32)
    assert np.sqrt((fold_down(place(x, "voice", EvalCtx(dur=1))) ** 2).mean()) == pytest.approx(np.sqrt((x**2).mean()), rel=0.02)


def test_stereo_exports_are_untouched_and_mistakes_are_explained(run, room, tmp_path):
    assert "2ch" in run("export", project=room, preset="wav", path=str(tmp_path / "s.wav"), wait=300).data["audio"]
    assert set(run("listen", project=room, surround=True).data["surround"]["rms_db"]) == set(CHANNELS)
    with pytest.raises(UserError, match="stereo only"):
        run("export", project=room, preset="mp3", options={"audio_channels": "5.1"}, wait=60)
    with pytest.raises(UserError, match="Unknown surround place"):
        run("edit", project=room, ops=[{"op": "set_track", "track": "mu", "surround": "ceiling"}])
