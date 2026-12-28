"""Music under a voice: the distance is measured on the sound, whatever the level of the files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from framewright.audio.engine import AudioEngine, voice_over_music
from framewright.core import transcript as tx

SR = 48000


def talk(level_db: float, seconds: float = 8.0) -> tuple[np.ndarray, list[dict]]:
    """Noise in bursts like syllables, three phrases with pauses; and its words."""
    rng = np.random.default_rng(3)
    n = int(seconds * SR)
    x = np.zeros(n)
    words = []
    for a, b in ((0.5, 2.2), (3.0, 4.8), (5.6, 7.2)):
        t = a
        while t < b:
            i, j = int(t * SR), int((t + 0.16) * SR)
            x[i:j] = rng.normal(size=j - i) * np.hanning(j - i)
            words.append({"t0": round(t, 3), "t1": round(t + 0.16, 3), "text": f"w{len(words)}", "conf": 1.0})
            t += 0.2
    on = np.abs(x) > 0
    return x * 10 ** (level_db / 20) / np.sqrt((x[on] ** 2).mean()), words


@pytest.fixture
def bed(run, tmp_path: Path):
    def go(voice_db: float, music_db: float, transcribe: bool = True, bus: str | None = "dialogue"):
        v, words = talk(voice_db)
        m = np.random.default_rng(5).normal(size=(len(v), 2)) * 10 ** (music_db / 20)
        sf.write(tmp_path / "v.wav", np.stack([v, v], 1), SR, subtype="FLOAT")
        sf.write(tmp_path / "m.wav", m, SR, subtype="FLOAT")
        p = run("project_create", name=f"duck {voice_db} {music_db} {transcribe} {bus}", format="320x180").data["project"]
        a, b = (x.split()[0] for x in run("media_import", project=p, paths=[str(tmp_path / "v.wav"), str(tmp_path / "m.wav")]).data["assets"])
        run("edit", project=p, ops=[{"op": "add_track", "type": "audio", "id": "vo", **({"bus": bus} if bus else {})}, {"op": "add", "asset": a, "track": "vo", "at": 0}])
        return p, a, b, words

    return go


def gap(engine, p: str) -> float:
    doc = engine.store(p).doc
    words = tx.timeline_words(doc, doc.seq())
    got = voice_over_music(AudioEngine(doc).mix(doc.seq(), stems=True), [(w.t0, w.t1) for w in words] if words else None)
    assert got is not None
    return got


@pytest.mark.parametrize(("voice_db", "music_db"), [(-20, -12), (-20, -24), (-33, -20), (-14, -30)])
def test_music_lands_under_the_voice(run, engine, bed, voice_db, music_db):
    p, a, b, words = bed(voice_db, music_db)
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": words})
    r = run("edit", project=p, ops=[{"op": "music", "asset": b, "fade_in": 0, "fade_out": 0}]).data["results"]
    assert 14 <= gap(engine, p) <= 20
    assert r["under_voice_db"] == pytest.approx(gap(engine, p), abs=0.2)
    d = run("listen", project=p).data
    assert 14 <= d["voice_over_music_db"] <= 20
    # in the pauses the music comes back up, but stays under the voice
    m = AudioEngine(engine.store(p).doc).mix(engine.store(p).doc.seq(), stems=True).buses["music"]
    level = lambda q, w: 10 * np.log10((m[int(q * SR) : int(w * SR)] ** 2).mean())
    assert level(7.75, 7.95) - level(3.2, 4.5) > 4


def test_a_track_ducks_to_a_target_or_by_an_amount(run, engine, bed):
    p, a, b, words = bed(-20, -20)
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": words})
    run("edit", project=p, ops=[{"op": "music", "asset": b, "gain_db": -3, "duck": False, "fade_in": 0, "fade_out": 0}])
    free = gap(engine, p)
    assert free == pytest.approx(3, abs=1.5)
    t = next(t.id for t in engine.store(p).doc.seq().tracks if t.bus == "music" and t.clips)
    r = run("edit", project=p, ops=[{"op": "duck", "track": t}]).data["results"]
    assert gap(engine, p) == pytest.approx(17, abs=1.5)
    assert r["under_voice_db"]["while_speaking"] == pytest.approx(gap(engine, p), abs=0.2)
    run("edit", project=p, ops=[{"op": "duck", "track": t, "target_db": 14}])
    assert gap(engine, p) == pytest.approx(14, abs=1.5)
    run("edit", project=p, ops=[{"op": "duck", "track": t, "amount_db": 6}])
    assert gap(engine, p) == pytest.approx(free + 6, abs=1)
    # the target follows later changes: a louder music file gain is taken back by more ducking
    run("edit", project=p, ops=[{"op": "duck", "track": t}, {"op": "set", "clip": f"track:{t}", "gain_db": 5}])
    assert gap(engine, p) == pytest.approx(17, abs=1.5)
    assert "ducks to 17dB under dialogue" in str(run("project_get", project=p).data["timeline"])


def test_quiet_music_is_reported_not_pushed_down(run, engine, bed):
    p, a, b, words = bed(-18, -30)
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": words})
    r = run("edit", project=p, ops=[{"op": "music", "asset": b, "gain_db": -14, "fade_in": 0, "fade_out": 0}]).data
    assert gap(engine, p) == pytest.approx(26, abs=1.5)
    assert any("hardly audible" in w for w in r["warnings"])


def test_untranscribed_footage_sound_does_not_bury_the_music(run, engine, bed):
    p, _a, b, _ = bed(-30, -20, bus=None)
    r = run("edit", project=p, ops=[{"op": "music", "asset": b, "fade_in": 0, "fade_out": 0}]).data["results"]
    assert r["gain_db"] == -14 and "under_voice_db" not in r
