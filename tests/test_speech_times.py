"""Word times must cover the sound of the words."""

from __future__ import annotations

import itertools

import numpy as np

from framewright.ai import _speech_asr as asr

SR = 16000


def sound(spans: list[tuple[float, float, float]], seconds: float) -> np.ndarray:
    """Noise at a level (dB) for each (start, end, level); very quiet elsewhere."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=int(seconds * SR)).astype(np.float32) * 0.0002
    for a, b, db in spans:
        i, j = int(a * SR), int(b * SR)
        x[i:j] += rng.normal(size=j - i).astype(np.float32) * 10 ** (db / 20)
    return x


def refined(words: list[dict], x: np.ndarray) -> list[dict]:
    lv = asr.levels(x)
    return asr.refine(words, lv, asr.quiet_line(lv))


def test_a_word_goes_on_behind_the_closure_of_a_t():
    # "testat-o?": the recogniser stopped at the closure before the last syllable, 0.41 s too early
    x = sound([(0.3, 0.6, -20), (0.68, 0.9, -22), (0.97, 1.13, -20), (1.2, 1.35, -26)], 2.2)
    got = refined([{"t0": 0.3, "t1": 0.58, "text": "cine", "conf": 1.0}, {"t0": 0.68, "t1": 0.94, "text": "testat-o?", "conf": 1.0}], x)
    assert abs(got[-1]["t1"] - 1.35) < 0.04
    assert got[0]["t1"] <= got[1]["t0"]


def test_a_breath_after_a_pause_is_not_the_word():
    x = sound([(0.3, 0.7, -20), (0.78, 1.0, -48), (1.4, 1.8, -20)], 2.4)
    got = refined([{"t0": 0.3, "t1": 0.7, "text": "one", "conf": 1.0}, {"t0": 1.4, "t1": 1.8, "text": "two", "conf": 1.0}], x)
    assert abs(got[0]["t1"] - 0.7) < 0.04 and abs(got[1]["t0"] - 1.4) < 0.04


def test_every_sound_of_a_known_line_belongs_to_a_word():
    x = sound([(0.05, 0.5, -20), (0.7, 0.8, -24), (1.0, 1.4, -20), (1.6, 1.9, -22)], 2.0)
    lv = asr.levels(x)
    thr = asr.quiet_line(lv)
    ws = [{"t0": 0.2, "t1": 0.5, "text": "a"}, {"t0": 1.0, "t1": 1.2, "text": "b"}]
    got = asr.cover(ws, lv, thr, 0.0, 2.0)
    assert abs(got[0]["t0"] - 0.05) < 0.02 and abs(got[-1]["t1"] - 1.9) < 0.02
    assert abs(got[0]["t1"] - 0.8) < 0.02  # as near to both: it ends the first word
    assert all(p["t1"] <= q["t0"] + 1e-9 for p, q in itertools.pairwise(got))
    assert asr.cover([], lv, thr, 0, 2) == []
