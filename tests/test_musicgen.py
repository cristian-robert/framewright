"""Music from a description: everything around the model, with a tiny stand-in for it. The model itself is tested only with FRAMEWRIGHT_MODEL_TESTS=1."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from framewright.ai import _music_ace as ace
from framewright.ai import tools_musicgen as gen
from framewright.ai.registry import Job
from framewright.core.errors import UserError

SR = 48000
heavy = pytest.mark.skipif(not os.environ.get("FRAMEWRIGHT_MODEL_TESTS"), reason="set FRAMEWRIGHT_MODEL_TESTS=1 to load models")


def noise(seconds: float, until: float) -> np.ndarray:
    x = np.random.default_rng(1).normal(0, 0.05, (round(seconds * SR), 2)).astype(np.float32)
    x[round(until * SR) :] = 0
    return x


# --------------------------------------------------------------------------- the switch


def test_it_is_not_offered_until_it_is_switched_on():
    code = "from framewright.ai.registry import tools; from framewright.server import catalog; print('music_generate' in tools(), 'music_generate' in str(catalog._items('media_tools')))"
    for value, want in (("0", "False False"), ("1", "True True")):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "FRAMEWRIGHT_MUSIC": value}, check=True).stdout
        assert out.strip().endswith(want), value


# --------------------------------------------------------------------------- length and ending


@pytest.mark.parametrize("gap", [1.4, 4.0, 5.8])
def test_the_music_ends_when_the_time_is_over(gap):
    """The model stops somewhat before the end of the length it is given."""
    asked = []

    def take(s: float) -> np.ndarray:
        asked.append(s)
        return noise(s, s - gap)

    x, end = gen.ending(take, 30.0, 4)
    assert len(x) == 30 * SR and end == "its own ending" and len(asked) <= 3
    assert 29.3 < gen.ends_at(x) <= 30


def test_music_that_never_ends_is_faded_out():
    x, end = gen.ending(lambda s: noise(s, s), 20.0, 4)
    assert len(x) == 20 * SR and "faded out over the last 2.5 s" in end
    level = [float(np.abs(x[round(t * SR) : round((t + 0.1) * SR)]).mean()) for t in (10, 17.3, 18.7, 19.88)]
    assert level[1] == pytest.approx(level[0], rel=0.1) and 0.3 < level[2] / level[0] < 0.7 and level[3] < 0.03 * level[0]


def test_a_take_with_a_long_gap_is_not_preferred_to_a_fade():
    gaps = iter([0.0, 9.0, 0.0, 9.0])
    x, end = gen.ending(lambda s: noise(s, s - next(gaps)), 20.0, 4)
    assert "faded out" in end and gen.ends_at(x) > 19


# --------------------------------------------------------------------------- the tool with a stand-in


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Calls of the model and of release()."""
    seen: dict[str, Any] = {"make": [], "released": 0}

    def make(words: str, seconds: float, seed: int, tell: Any, **kw: Any) -> np.ndarray:
        seen["make"].append((seconds, kw))
        return noise(seconds, seconds if kw.get("loop") else seconds - 4)

    monkeypatch.setattr(ace, "fetch", lambda tell: None)
    monkeypatch.setattr(ace, "make", make)
    monkeypatch.setattr(ace, "release", lambda: seen.update(released=seen["released"] + 1))
    monkeypatch.setattr(gen, "_tempo", lambda job, path: {"bpm": 97.0, "beats": [0.0], "key": "C major"})
    seen["run"] = lambda **p: gen.music_generate(Job(tmp_path), None, {"prompt": "soft piano", "duration": 12.345, "bpm": None, "key": None, "meter": "4/4", "seed": 1, "loop": False, "lyrics": None, "loudness": -16.0, **p})
    return seen


def test_length_loudness_and_peaks_of_the_file(fake):
    import soundfile as sf

    r = fake["run"]()
    x, sr = sf.read(r.assets[0].path)
    assert sr == SR and len(x) == round(12.345 * SR) and np.abs(x).max() < 0.9
    assert r.data["seconds"] == 12.345 and r.data["lufs"] == pytest.approx(-16, abs=0.2) and r.data["true_peak_db"] <= -0.99 and r.data["clipped_samples"] == 0
    assert r.data["ending"] == "its own ending" and fake["released"] == 1


def test_a_loop_is_whole_bars_and_whole_steps_of_the_model(fake):
    r = fake["run"](loop=True, bpm=118, duration=20)
    (seconds, kw), *more = fake["make"]
    assert not more and kw["loop"] and kw["bpm"] == 118 and seconds * ace.FPS == pytest.approx(round(seconds * ace.FPS), abs=1e-9)
    assert seconds == pytest.approx(10 * 4 * 60 / 118, abs=0.021) and r.data["loop"].startswith("10 bars at 118 bpm") and "ending" not in r.data
    fake["make"].clear()
    fake["run"](loop=True, duration=20)  # no tempo given: the one of a first take is kept
    assert len(fake["make"]) == 2 and fake["make"][1][1]["bpm"] == 97


def test_a_tempo_that_was_missed_is_said(fake):
    assert "asked for 80 bpm and came out at 97" in fake["run"](bpm=80).data["note"]
    assert "note" not in fake["run"](bpm=97).data and "note" not in fake["run"](bpm=194).data


def test_wrong_requests_and_failures_give_the_memory_back(fake, monkeypatch):
    for p, why in (({"prompt": " "}, "needs a prompt"), ({"bpm": 300}, "outside 40..220"), ({"key": "H major"}, "not a key"), ({"loop": True, "lyrics": "la la la, we sing along"}, "loop cannot have lyrics")):
        with pytest.raises(UserError, match=why):
            fake["run"](**p)
    assert not fake["make"] and fake["released"] == 4
    monkeypatch.setattr(ace, "make", lambda *a, **k: np.zeros((round(a[1] * SR), 2), np.float32))
    with pytest.raises(UserError, match="silence"):
        fake["run"]()
    assert fake["released"] == 5


# --------------------------------------------------------------------------- the network, with a few random numbers for weights


def tiny_net() -> ace.Net:
    import mlx.core as mx

    h, r = 32, np.random.default_rng(5)
    cfg = {"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "rms_norm_eps": 1e-6, "sliding_window": 8, "rope_theta": 1e6, "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"]}
    w: dict[str, Any] = {}

    def put(name: str, *shape: int, bias: bool = False) -> None:
        w[f"{name}.weight"] = mx.array(r.normal(0, 0.1, shape).astype(np.float32))
        if bias:
            w[f"{name}.bias"] = mx.zeros(shape[0])

    for t in ("time_embed", "time_embed_r"):
        put(f"decoder.{t}.linear_1", h, 256, bias=True), put(f"decoder.{t}.linear_2", h, h, bias=True), put(f"decoder.{t}.time_proj", 6 * h, h, bias=True)
    put("decoder.proj_in.1", h, 2, 192, bias=True), put("decoder.proj_out.1", 64, 2, h, bias=True), put("decoder.condition_embedder", h, h, bias=True)
    for i in range(2):
        p = f"decoder.layers.{i}"
        w[f"{p}.scale_shift_table"] = mx.zeros((1, 6, h))
        for n in ("self_attn", "cross_attn"):
            put(f"{p}.{n}.q_proj", 32, h), put(f"{p}.{n}.k_proj", 16, h), put(f"{p}.{n}.v_proj", 16, h), put(f"{p}.{n}.o_proj", h, 32)
            w[f"{p}.{n}.q_norm.weight"] = w[f"{p}.{n}.k_norm.weight"] = mx.ones(16)
        put(f"{p}.mlp.gate_proj", 48, h), put(f"{p}.mlp.up_proj", 48, h), put(f"{p}.mlp.down_proj", h, 48)
        for n in ("self_attn_norm", "cross_attn_norm", "mlp_norm"):
            w[f"{p}.{n}.weight"] = mx.ones(h)
    w["decoder.scale_shift_table"], w["decoder.norm_out.weight"] = mx.zeros((1, 2, h)), mx.ones(h)
    return ace.Net(w, cfg)


def tiny_sound() -> ace.Sound:
    import mlx.core as mx

    r, c = np.random.default_rng(6), 4
    w: dict[str, Any] = {}

    def conv(name: str, *shape: int) -> None:
        w[f"{name}.weight"], w[f"{name}.bias"] = mx.array(r.normal(0, 0.15, shape).astype(np.float32)), mx.zeros(shape[0])

    def snake(name: str) -> None:
        w[f"{name}.alpha"], w[f"{name}.beta"] = mx.zeros(c), mx.zeros(c)

    conv("decoder.conv1", c, 7, 64), conv("decoder.conv2", 2, 7, c), snake("decoder.snake1")
    for i, up in enumerate(ace.Sound.UP):
        p = f"decoder.block.{i}"
        snake(f"{p}.snake1"), conv(f"{p}.conv_t1", c, 2 * up, c)
        for j in (1, 2, 3):
            snake(f"{p}.res_unit{j}.snake1"), snake(f"{p}.res_unit{j}.snake2"), conv(f"{p}.res_unit{j}.conv1", c, 7, c), conv(f"{p}.res_unit{j}.conv2", c, 1, c)
    return ace.Sound(w)


def test_decoding_in_pieces_gives_the_same_sound(monkeypatch):
    import mlx.core as mx

    sound, z = tiny_sound(), mx.array(np.random.default_rng(7).normal(size=(1, 75, 64)).astype(np.float32))
    whole = np.array(sound.decode(z)[0])
    assert whole.shape == (75 * ace.HOP, 2) and np.abs(whole).max() > 1e-3
    monkeypatch.setattr(ace, "PIECE", 20)
    parts = ace._decode(sound, z, 75 * ace.HOP - 100, False, lambda f: None)
    assert len(parts) == 75 * ace.HOP - 100 and np.abs(parts - whole[:-100]).max() < 1e-3 * np.abs(whole).max()
    # as a loop it does not matter where it starts
    a = ace._decode(sound, z, 75 * ace.HOP, True, lambda f: None)
    b = ace._decode(sound, mx.roll(z, 30, axis=1), 75 * ace.HOP, True, lambda f: None)
    assert np.abs(np.roll(a, 30 * ace.HOP, axis=0) - b).max() < 1e-3 * np.abs(whole).max()


@pytest.mark.parametrize("n", [40, 41])
def test_closing_a_loop_leaves_the_rest_alone(n):
    import mlx.core as mx

    r = np.random.default_rng(8)
    old, noise_, words, context = (mx.array(r.normal(size=s).astype(np.float32)) for s in ((1, n, 64), (1, n, 64), (1, 5, 32), (1, n, 128)))
    mine = np.zeros((1, n, 1), bool)
    mine[:, 15:25] = True
    x = np.array(ace._paint(tiny_net(), words, context, noise_, lambda f: None, (old, mx.array(mine))))
    assert x.shape == (1, n, 64) and np.allclose(x[:, :15], np.array(old)[:, :15], atol=1e-5) and np.allclose(x[:, 25:], np.array(old)[:, 25:], atol=1e-5)
    assert np.abs(x[:, 15:25] - np.array(old)[:, 15:25]).mean() > 0.1


def test_the_prompt_has_the_layout_the_model_was_trained_on():
    assert ace.prompt("soft piano", 30.5, 80, None, "4/4") == (
        "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\nsoft piano\n\n"
        "# Metas\n- bpm: 80\n- timesignature: 4/4\n- keyscale: N/A\n- duration: 30 seconds\n<|endoftext|>\n"
    )


# --------------------------------------------------------------------------- memory


def test_memory_is_limited_and_given_back(monkeypatch):
    import mlx.core as mx

    net, limits, cleared = tiny_net(), [], []
    monkeypatch.setattr(ace, "_all", lambda: (net, None, None, None, None))
    monkeypatch.setattr(mx, "set_cache_limit", limits.append)
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(1))

    def broken(n: ace.Net, *a: Any) -> np.ndarray:
        n.near(50, mx.float32), n.rope(50)
        raise RuntimeError("stopped")

    monkeypatch.setattr(ace, "_make", broken)
    with pytest.raises(RuntimeError, match="stopped"):
        ace.make("x", 10, 1, lambda f, m: None)
    assert limits == [4 << 30] and cleared and not net.masks and not net.ropes
    with pytest.raises(ValueError, match="whole number"):
        ace.make("x", 10.01, 1, lambda f, m: None, loop=True)

    kept = mx.ones(1000)
    mx.eval(kept)
    monkeypatch.setattr(ace, "MOST", 1)
    with pytest.raises(UserError, match="was stopped"):
        ace._room()


# --------------------------------------------------------------------------- the model itself


@heavy
def test_a_real_track(tmp_path):
    import mlx.core as mx

    mx.reset_peak_memory()
    r = gen.music_generate(Job(tmp_path), None, {"prompt": "uplifting indie pop, bright electric guitars, claps, bass", "duration": 20.0, "bpm": 118, "key": None, "meter": "4/4", "seed": 1, "loop": False, "lyrics": None, "loudness": -16.0})
    d = r.data
    assert d["seconds"] == 20 and abs(d["bpm"] / 118 - 1) < 0.03 and d["clipped_samples"] == 0 and d["true_peak_db"] <= -0.9 and d["longest_silence"] < 1.5
    assert mx.get_peak_memory() < 24 << 30 and mx.get_active_memory() + mx.get_cache_memory() < 2 << 30
