"""Audio library: every effect and preset, every sound effect, every music style."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from framewright.audio import fx_voice, music, sfx
from framewright.audio import registry as reg
from framewright.audio.fx_plugins import installed_plugins
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import AudioFx

SR = 48000
SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "tos_a.mov"
TABLE = reg.all_fx()

# These do nothing until told to: the values make them act.
NEUTRAL = {"gain": {"db": -6}, "parametric_eq": {"mid_gain": 6}, "graphic_eq": {"b1000": 6}, "limiter": {"drive_db": 9}}
HOSTS = {"vst3", "au"}


def run(fid: str, x: np.ndarray, **params) -> np.ndarray:
    return reg.apply_chain(x, SR, [AudioFx(type=fid, params=params)], EvalCtx(t=0, dur=len(x) / SR))


@pytest.fixture(scope="session")
def speech(tmp_path_factory) -> np.ndarray:
    """One second of real dialogue with the faults the repair effects look for: hum, a click, clipping, a plosive and a breath in a pause."""
    import subprocess

    from framewright.core.paths import ffmpeg

    f = tmp_path_factory.mktemp("audio") / "s.f32"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", "2.0", "-i", str(SAMPLE), "-t", "1.0", "-ac", "2", "-ar", str(SR), "-f", "f32le", str(f)], check=True)
    x = np.fromfile(f, np.float32).reshape(-1, 2)[:SR].copy()
    x *= 0.6 / np.abs(x).max()
    a, b = int(0.45 * SR), int(0.88 * SR)
    x[a:b] *= 0.01
    a = int(0.68 * SR)
    breath = signal.lfilter(*signal.butter(1, [700, 3500], "bp", fs=SR), np.random.default_rng(3).standard_normal(b - a))
    x[a:b] += (0.02 * np.hanning(b - a) * breath / breath.std())[:, None].astype(np.float32)
    t = np.arange(len(x)) / SR
    x += (0.002 * sum(np.sin(2 * np.pi * 50 * k * t) / k for k in range(1, 7)))[:, None].astype(np.float32)
    x += np.random.default_rng(0).standard_normal(x.shape).astype(np.float32) * 0.0008
    x[int(0.93 * SR) : int(0.93 * SR) + 9] += 0.4 * np.array([1, -1, 1, -1, 1, -1, 1, -1, 1], np.float32)[:, None]
    p = int(0.3 * SR)
    x[p : p + 3600] += (0.5 * np.exp(-np.arange(3600) / 900) * np.sin(2 * np.pi * 55 * np.arange(3600) / SR))[:, None].astype(np.float32)
    x[:, 1] = np.roll(x[:, 1], 12) * 0.9
    return np.clip(x, -0.42, 0.42)


CASES = [(k, p) for k, s in TABLE.items() if k not in HOSTS for p in (None, *s.presets)]


def test_breadth():
    cats = {s.category for s in TABLE.values()}
    assert {"dynamics", "eq", "space", "modulation", "voice", "creative", "restore", "plugins"} <= cats
    assert len(TABLE) >= 100
    assert len(sfx.SFX) >= 200
    assert len(music.STYLES) >= 18


@pytest.mark.parametrize("fid", sorted({k for k, _ in CASES}))
def test_effect_and_presets(fid, speech):
    for name, p in CASES:
        if name != fid:
            continue
        params = {"preset": p} if p else dict(NEUTRAL.get(fid, {}))
        y = run(fid, speech, **params)
        what = f"{fid}:{p}"
        assert y.shape == speech.shape, what
        assert np.isfinite(y).all(), what
        assert np.abs(y).max() > 1e-3, f"{what} is silent"
        assert np.abs(y).max() < 4, f"{what} explodes"
        if (fid, p) in {("limiter", "safety")}:
            continue
        d = float(np.sqrt(((y - speech) ** 2).mean()) / np.sqrt((speech**2).mean()))
        assert d > 1e-4, f"{what} changes nothing"


def test_effects_accept_tiny_and_silent_input():
    zero, tiny = np.zeros((4800, 2), np.float32), np.full((40, 2), 0.1, np.float32)
    for fid in TABLE:
        if fid in HOSTS:
            continue
        for x in (zero, tiny):
            y = run(fid, x)
            assert y.shape == x.shape and np.isfinite(y).all(), fid


def test_keyframed_parameters(speech):
    sweep = {"kf": [{"t": 0, "v": 200}, {"t": 1, "v": 9000}]}
    rng = np.random.default_rng(1)
    x = np.repeat(rng.standard_normal((SR, 1)).astype(np.float32) * 0.1, 2, 1)
    y = run("filter_sweep", x, cutoff=sweep)
    cen = [centroid(y[a : a + 9600, 0]) for a in (2400, 36000)]
    assert cen[1] > cen[0] * 4
    for fid, k, a, b in (("compressor", "threshold_db", -10, -40), ("reverb_hall", "wet", 0, 1), ("tremolo", "rate", 2, 12), ("pitch", "semitones", 0, 7), ("binaural_pan", "azimuth", -90, 90)):
        assert np.isfinite(run(fid, speech, **{k: {"kf": [{"t": 0, "v": a}, {"t": 1, "v": b}]}})).all()


def centroid(x: np.ndarray) -> float:
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float((s * np.fft.rfftfreq(len(x), 1 / SR)).sum() / s.sum())


def voice_like(seconds: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Buzz with vowel resonances and a gliding, wobbling pitch."""
    t = np.arange(int(seconds * SR)) / SR
    f = 130 * 2 ** (0.2 * np.sin(2 * np.pi * 0.4 * t) + 0.02 * np.sin(2 * np.pi * 5 * t))
    src = signal.sawtooth(2 * np.pi * np.cumsum(f) / SR).astype(np.float32)
    from framewright.audio.fx_eq import rbj, sosf

    y = sum(sosf(src, rbj("bandpass", c, SR, 6)) * g for c, g in ((700, 1), (1150, 0.6), (2500, 0.3)))
    return np.repeat(y[:, None], 2, 1) * 0.4, f


def test_autotune_lands_on_the_scale():
    x, _ = voice_like()
    y = run("autotune", x, key="C", scale="minor", speed=1.0)
    f0, conf, hop = fx_voice.track_pitch(y, SR)
    t = np.arange(len(f0)) * hop / SR
    ok = (conf > 0.8) & (t > 0.1) & (t < 1.85)
    note = 69 + 12 * np.log2(f0[ok] / 440)
    grid = np.array([o * 12 + s for o in range(11) for s in (0, 2, 3, 5, 7, 8, 10)], float)
    off = np.abs(note[:, None] - grid[None]).min(1) * 100
    assert np.median(off) < 6


@pytest.mark.parametrize("semis", [-7, 5, 12])
def test_pitch_shift_is_exact(semis):
    x, f = voice_like()
    y = run("pitch", x, semitones=semis)
    f0, conf, hop = fx_voice.track_pitch(y, SR, 50, 900)
    ref = np.interp(np.arange(len(f0)) * hop / SR, np.arange(len(f)) / SR, f)
    ok = conf > 0.7
    assert abs(np.median(12 * np.log2(f0[ok] / ref[ok])) - semis) < 0.1


def test_repair_effects_repair():
    x, _ = voice_like()
    t = np.arange(len(x)) / SR
    x = x * (np.sin(2 * np.pi * 1.5 * t) > 0)[:, None].astype(np.float32)

    def err(y):
        return 10 * np.log10(((y - x) ** 2).mean() / (x**2).mean())

    hum = x + (0.05 * np.sin(2 * np.pi * 50.2 * t) + 0.03 * np.sin(2 * np.pi * 100.4 * t))[:, None].astype(np.float32)
    assert err(run("dehum", hum)) < err(hum) - 6
    noisy = x + np.random.default_rng(2).standard_normal(x.shape).astype(np.float32) * 0.01
    quiet = np.sin(2 * np.pi * 1.5 * t) < -0.5
    clean = run("denoise", noisy)
    assert np.sqrt((clean[quiet] ** 2).mean()) < 0.2 * np.sqrt((noisy[quiet] ** 2).mean())
    clicks = x.copy()
    for i in range(5000, len(x) - 5000, 9001):
        clicks[i : i + 6] += 0.5
    assert err(run("declick", clicks)) < err(clicks) - 6
    lim = float(np.abs(x).max()) * 0.6
    clipped = np.clip(x, -lim, lim)
    assert err(run("declip", clipped, headroom_db=0)) < err(clipped) - 3


def test_limiter_never_exceeds_the_ceiling(speech):
    assert np.abs(run("limiter", speech, drive_db=20, ceiling_db=-3)).max() <= 10 ** (-3 / 20) + 1e-4


def test_helpful_errors(speech):
    with pytest.raises(UserError, match="set path"):
        run("vst3", speech)
    with pytest.raises(UserError, match="No VST3 plugin"):
        run("vst3", speech, path="definitely not installed")
    with pytest.raises(UserError, match="Unknown sound"):
        sfx.render("nope")
    with pytest.raises(UserError, match="Unknown music style"):
        music.compose("polka", 5)
    with pytest.raises(UserError, match="not a note"):
        run("vocoder", speech, notes="H9")
    with pytest.raises(UserError, match="JSON"):
        run("parametric_eq", speech, bands="[{")
    assert isinstance(installed_plugins(), list)


# --------------------------------------------------------------------------- sound effects


@pytest.mark.parametrize("sid", sorted(sfx.SFX))
def test_sfx(sid):
    s = sfx.SFX[sid]
    y = sfx.render(sid)
    a = np.abs(y).max(1)
    assert y.dtype == np.float32 and y.ndim == 2 and y.shape[1] == 2
    assert np.isfinite(y).all()
    assert 0.68 < a.max() < 0.73, "peak near -3 dBFS"
    assert abs(float(y.mean())) < 0.01
    assert float(np.sqrt((y**2).mean())) > 0.008
    if s.loop:
        assert len(y) == int(s.duration * SR)
        jump = np.abs(y[0] - y[-1]).max()
        assert jump <= np.abs(np.diff(y, axis=0)).max() * 1.05, "seam"
    elif not s.builds:
        assert np.flatnonzero(a > 0.05 * a.max())[0] / SR < 0.05, "starts late"
    if not s.loop:
        assert a[-1] < 0.02, "ends abruptly"


def test_sfx_params_seeds_and_files(tmp_path, monkeypatch):
    a, b = sfx.render("pop", seed=0), sfx.render("pop", seed=0)
    assert np.array_equal(a, b)
    assert not np.array_equal(sfx.render("rain_light", {"duration": 1}, 0), sfx.render("rain_light", {"duration": 1}, 1))
    assert centroid(sfx.render("ding", {"pitch": 12})[:, 0]) > centroid(sfx.render("ding")[:, 0]) * 1.6
    assert len(sfx.render("riser_noise", {"duration": 2.0})) < len(sfx.render("riser_noise", {"duration": 4.0}))
    mono = sfx.render("whoosh_left_right", {"width": 0})
    assert np.allclose(mono[:, 0], mono[:, 1])
    monkeypatch.setattr(sfx, "cache_dir", lambda kind="": tmp_path)
    f = sfx.render_file("click")
    stamp = Path(f).stat().st_mtime_ns
    assert sfx.render_file("click") == f and Path(f).stat().st_mtime_ns == stamp
    assert {"id", "name", "category", "desc", "tags", "duration"} <= set(sfx.listing()[0])
    assert any(s["id"] == "coin" for s in sfx.listing(query="game money"))
    with pytest.raises(UserError, match="no parameter"):
        sfx.render("pop", {"colour": 1})


# --------------------------------------------------------------------------- music


def flux(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.pad(x.mean(1), (512, 1024))
    fr = np.lib.stride_tricks.sliding_window_view(m, 1024)[::240]
    s = np.log1p(100 * np.abs(np.fft.rfft(fr * np.hanning(1024), axis=1)))
    f = np.maximum(np.diff(s, axis=0, prepend=s[:1]), 0).mean(1)
    return np.arange(len(f)) * 240 / SR, f


@pytest.mark.parametrize("style", sorted(music.STYLES))
def test_music_style(style):
    d = 12.0
    x, m = music.compose(style, d, seed=1)
    assert len(x) == round(d * SR) and x.dtype == np.float32
    assert np.isfinite(x).all() and np.abs(x).max() <= 0.9
    assert abs(m["lufs"] + 16) < 1.5
    assert m["sections"][0]["start"] == 0 and m["sections"][-1]["end"] == d
    assert all(abs(a["end"] - b["start"]) < 1e-3 for a, b in zip(m["sections"], m["sections"][1:]))
    assert np.allclose(np.diff(m["beats"]), 60 / m["bpm"], atol=2e-4)
    assert set(m["bars"]) <= set(m["beats"])
    assert np.abs(x[-48:]).max() < 0.01, "fades out completely"
    assert np.sqrt((x[: SR * 2] ** 2).mean()) > 1e-3, "starts with music"
    if music.STYLES[style].kit:  # drums land on the grid
        t, f = flux(x)
        b = np.array([q for q in m["beats"] if q <= m["last_hit"]])
        shift = np.arange(-0.1, 0.101, 0.005)
        score = [np.mean(np.interp(b + s, t, f)) for s in shift]
        assert abs(shift[int(np.argmax(score))]) <= 0.02


def test_music_options(tmp_path, monkeypatch):
    x, m = music.compose("house", 20, bpm=125, key="C major", sections=["intro", "main", "break", "main", "outro"], seed=2)
    assert m["bpm"] == 125 and m["key"] == "Am"  # C major is read as its relative minor
    assert [s["name"] for s in m["sections"]] == ["intro", "main", "break", "main", "outro"]
    assert len(x) == 20 * SR
    for d in (1.0, 2.5, 5.0, 7.77):
        y, _ = music.compose("documentary", d)
        assert len(y) == round(d * SR) and np.abs(y).max() > 0.05
    a, b = music.compose("lofi", 6, seed=5)[0], music.compose("lofi", 6, seed=5)[0]
    assert np.array_equal(a, b)
    monkeypatch.setattr(music, "cache_dir", lambda kind="": tmp_path)
    p, meta = music.compose_file("lofi", 6, seed=5)
    assert Path(p).exists() and music.compose_file("lofi", 6, seed=5) == (p, meta)


def test_music_stays_in_key():
    x, m = music.compose("hopeful_piano", 16, key="D")
    w = 16384
    fr = np.lib.stride_tricks.sliding_window_view(x.mean(1), w)[::8192]
    s = (np.abs(np.fft.rfft(fr * np.hanning(w), axis=1)) ** 2).sum(0)
    f = np.fft.rfftfreq(w, 1 / SR)
    k = (f > 120) & (f < 1200)
    pc = np.round(69 + 12 * np.log2(f[k] / 440)).astype(int) % 12
    c = np.bincount(pc, s[k], 12)
    assert m["key"] == "D"
    assert sum(c[(2 + i) % 12] for i in music.MAJOR) / c.sum() > 0.93
