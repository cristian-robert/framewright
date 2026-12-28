"""Speech and sound tools. Tests that load models run only with FRAMEWRIGHT_MODEL_TESTS=1."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from framewright.ai import _speech_apple as apple
from framewright.ai import _speech_asr as asr
from framewright.ai import _speech_beats as bt
from framewright.ai import _speech_studio as studio
from framewright.ai import _speech_text as txt
from framewright.ai import _speech_translate as tr
from framewright.ai import _speech_voice as vo
from framewright.ai import registry as reg
from framewright.ai import tools_audio, tools_speech  # noqa: F401 - registers
from framewright.core.errors import UserError
from framewright.media.probe import probe
from framewright.media.shown import bare

heavy = pytest.mark.skipif(not os.environ.get("FRAMEWRIGHT_MODEL_TESTS"), reason="set FRAMEWRIGHT_MODEL_TESTS=1 to load models")
helper = pytest.mark.skipif(not apple.available(), reason="bin/fw-audio is not built")
SR = 48000


def words(text: str, step: float = 0.3, gap: float = 0.06) -> list[dict]:
    """'a b |1 c' = words of `step` seconds; |n is a pause of n seconds."""
    out, t = [], 0.2
    for w in text.split():
        if w.startswith("|"):
            t += float(w[1:])
            continue
        out.append({"t0": round(t, 3), "t1": round(t + step - gap, 3), "text": w, "conf": 0.9})
        t += step
    return out


def run(tid: str, path: Path | None, params: dict | None = None, out: Path | None = None, transcript: dict | None = None) -> reg.Result:
    t = reg.get(tid)
    seen: list[float] = []
    job = reg.Job(out=out or Path("."), on_progress=lambda f, m: seen.append(f), transcript=transcript)
    r = t.fn(job, bare(probe(path), "a test") if path else None, reg.check_params(t, params or {}))
    assert all(0 <= f <= 1 for f in seen)
    json.dumps(r.data)
    json.dumps(r.sidecar)
    json.dumps(r.transcript)
    return r


def noise_words(n: int = 12, seed: int = 0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Bursts of noise with known edges, standing in for words."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=16000 * (n + 1)).astype(np.float32) * 0.0005
    spans = []
    t = 0.3
    for _ in range(n):
        d = float(rng.uniform(0.2, 0.5))
        a, b = int(t * 16000), int((t + d) * 16000)
        x[a:b] += rng.normal(size=b - a).astype(np.float32) * 0.1
        spans.append((t, t + d))
        t += d + float(rng.uniform(0.08, 0.5))
    return x[: int((t + 0.3) * 16000)], spans


# ---- text


def test_fillers_and_stutters():
    w = words("So, um, I think the the best |0.3 uh |0.3 option is, you know, this one. I was like really tired. It is very very good. |2 We we were in the in the house.")
    hits = txt.fillers(w, "en", {"sounds", "stutters", "hedges", "pauses"}, 1.0, w[-1]["t1"], 0.5)
    got = [(h["kind"], h["text"]) for h in hits]
    assert ("filler", "um,") in got and ("filler", "uh") in got
    assert ("repeat", "the") in got and ("repeat", "We") in got and ("repeat", "in the") in got
    assert ("hedge", "you know,") in got
    assert not any(t in ("like", "very") for _, t in got)
    assert sum(k == "pause" for k, _ in got) == 1


@pytest.mark.parametrize(("lang", "text", "yes", "no"), [
    ("ro", "Deci, ăăă, eu cred că că asta este. A venit și a plecat. E un film foarte foarte bun.", {"ăăă,", "că"}, {"A", "a", "E", "foarte"}),
    ("de", "Also, ähm, ich habe das das Buch um drei Uhr. Er ist da.", {"ähm,", "das"}, {"um", "Er"}),
    ("pt", "Eu acho que um carro é bom.", set(), {"um", "é"}),
    ("fr", "Euh, je je pense que oui.", {"Euh,", "je"}, set()),
    ("es", "Eh, este libro es bueno.", {"Eh,"}, {"este"}),
    ("it", "Ehm, io penso che è vero.", {"Ehm,"}, {"è"}),
])  # fmt: skip
def test_fillers_know_the_language(lang, text, yes, no):
    w = words(text)
    got = {h["text"] for h in txt.fillers(w, lang, {"sounds", "stutters"}, 1, 99, 0.5)}
    assert yes <= got
    assert not (no & got)


def test_retakes_keep_the_last_complete_take():
    w = words("Welcome to the channel. |1 Today we are going to |1 Today we are going to talk about |0.9 Today we are going to talk about lighting. |0.5 I like dogs. I like cats.")
    g = txt.retakes(w)
    assert len(g) == 1
    assert g[0]["keep"] == 2 and g[0]["takes"][2]["complete"] and not g[0]["takes"][0]["complete"]
    assert g[0]["cut"][0][0] == g[0]["takes"][0]["t0"] and g[0]["cut"][-1][1] == g[0]["takes"][2]["t0"]


def test_align_and_spread():
    heard = [{"t0": 0, "t1": 0.2, "text": "in"}, {"t0": 0.2, "t1": 0.5, "text": "10"}, {"t0": 0.5, "t1": 1, "text": "minutes"}, {"t0": 1.2, "t1": 1.6, "text": "well"}, {"t0": 1.6, "t1": 2, "text": "go."}]
    got = txt.align(["In", "ten", "minutes,", "we'll", "go"], heard, 2)
    assert [round(w["t0"], 2) for w in got] == [0, 0.2, 0.5, 1.2, 1.6]
    missing = txt.align(["we", "really", "will", "go"], [{"t0": 0, "t1": 0.3, "text": "we"}, {"t0": 1.0, "t1": 1.4, "text": "go"}], 2)
    assert [w["text"] for w in missing] == ["we", "really", "will", "go"]
    assert all(a["t1"] <= b["t0"] + 1e-6 for a, b in itertools.pairwise(missing))
    s = txt.spread("one two three four", 1.0, 3.0, [(1.8, 2.2)])
    assert s[0]["t0"] == 1.0 and abs(s[-1]["t1"] - 3.0) < 0.01
    assert all(a["t1"] <= b["t0"] + 1e-6 for a, b in itertools.pairwise(s))


def test_guess_language():
    for lang, t in {"ro": "Astăzi vă arăt cum se montează un film", "en": "This is how it is done", "es": "Hoy quiero mostrar cómo se corta un vídeo", "fr": "Aujourd'hui je vous montre comment faire", "de": "Heute zeige ich Ihnen, wie das geht", "it": "Oggi vi mostro come tagliare un video", "pt": "Hoje eu vou mostrar como cortar um vídeo"}.items():
        assert txt.guess_language(t)[0] == lang


# ---- transcripts


def test_refine_snaps_words_to_the_sound():
    x, spans = noise_words()
    rng = np.random.default_rng(1)
    rough = [{"t0": a + rng.uniform(-0.06, 0.06), "t1": b + rng.uniform(-0.06, 0.06), "text": f"w{i}", "conf": 1.0} for i, (a, b) in enumerate(spans)]
    lv = asr.levels(x)
    got = asr.refine(rough, lv, asr.quiet_line(lv))
    for w, (a, b) in zip(got, spans):
        assert abs(w["t0"] - a) < 0.035 and abs(w["t1"] - b) < 0.045
    assert all(p["t1"] <= q["t0"] for p, q in itertools.pairwise(got))


def test_invented_text_is_dropped():
    talk = [{"t0": 1 + i * 0.3, "t1": 1.25 + i * 0.3, "text": t, "conf": 0.9} for i, t in enumerate(["This", "is", "what", "was", "said."])]
    ghost = [{"t0": 20.0, "t1": 20.4, "text": "Thank", "conf": 0.3}, {"t0": 20.4, "t1": 20.6, "text": "you.", "conf": 0.3}]
    loop = [{"t0": 5 + i * 0.2, "t1": 5.15 + i * 0.2, "text": "go", "conf": 0.9} for i in range(12)]
    got = asr.drop_invented([*talk, *loop, *ghost], [(1.0, 2.6), (5.0, 7.5)])
    assert " ".join(w["text"] for w in got) == "This is what was said. go"


def test_fuse_keeps_hesitations_from_the_literal_engine():
    clean = words("And that was the pocket model. You could put it on a chip.")
    literal = words("And and that was the pocket model. Um you could put it on a a chip.")
    text = " ".join(w["text"] for w in asr.fuse(clean, literal, "en"))
    assert text == "And and that was the pocket model. Um, you could put it on a a chip."


def test_a_listed_name_never_adds_words():
    # what the engines gave for samples/tos_a.mov at 17 s with vocabulary Celia, Thom: a mumble became "Thom" five times
    base = [{"t0": 16.6, "t1": 16.9, "text": "robotic", "conf": 0.98}, {"t0": 17.0, "t1": 17.3, "text": "claws", "conf": 0.93}, {"t0": 17.45, "t1": 17.6, "text": "put", "conf": 0.25}, {"t0": 17.6, "t1": 17.85, "text": "it", "conf": 0.62}, {"t0": 17.9, "t1": 18.0, "text": "on", "conf": 0.34}, {"t0": 18.0, "t1": 18.1, "text": "our", "conf": 0.74}, {"t0": 18.1, "t1": 18.5, "text": "tongue!", "conf": 1.0}]
    loop = [{"t0": 17.45 + i * 0.15, "t1": 17.6 + i * 0.15, "text": "Thom", "conf": 0.0} for i in range(5)]
    sure = [{**w, "conf": 0.9} for w in loop]
    text = [w["text"] for w in base]
    for hinted in (loop, sure):
        assert [w["text"] for w in asr.take_names(base, hinted, ["Celia", "Thom"])] == text
    # nor may a loop the literal engine does not believe in pass for a stutter
    assert [w["text"] for w in asr.fuse(base, [*base[:2], *loop], "en")] == text


def test_a_listed_name_replaces_what_sounds_like_it():
    base = words("Yesterday Siobhan and Tom met Iona Popscu in Kludge, said them all.")
    # the real pass gives names it was told about a confidence near zero
    hinted = [{**w, "conf": 0.0} for w in words("Yesterday Siobhan and Thom met Ioana Popescu in Cluj, said Thom all.")]
    got = asr.take_names(base, hinted, ["Thom", "Ioana Popescu", "Cluj"])
    assert " ".join(w["text"] for w in got) == "Yesterday Siobhan and Thom met Ioana Popescu in Cluj, said them all."
    assert [w["t0"] for w in got] == [w["t0"] for w in base]
    unsure = [{**w, "conf": 0.3} for w in base]
    assert asr.take_names(unsure, hinted, ["Thom"])[-2]["text"] == "them"
    split = asr.take_names(words("We use frame right, daily."), words("We use Framewright |0.3 daily."), ["Framewright"])
    assert " ".join(w["text"] for w in split) == "We use Framewright, daily."


def test_names_are_respelled():
    got = asr.fix_names(words("Open frame right, then cloud code."), ["Framewright", "Claude Code"])
    assert " ".join(w["text"] for w in got) == "Open Framewright, then Claude Code."
    whole = "We moved everything to Kubernetes and the Cloud Code."
    assert " ".join(w["text"] for w in asr.fix_names(words(whole), ["Kubernetes", "Claude Code"])) == whole.replace("Cloud", "Claude")


def test_chunks_cover_all_speech_and_stay_short():
    spans = [(0.5, 9), (9.4, 20), (20.3, 31), (31.2, 75), (90, 92)]
    lv = np.full(20000, -30.0, np.float32)
    got = asr.chunks(spans, lv, 100, 28)
    assert all(b - a <= 28.01 for a, b in got)
    assert all(p[1] <= q[0] + 1e-6 for p, q in itertools.pairwise(got))
    for a, b in spans:
        assert abs(sum(max(0, min(b, d) - max(a, c)) for c, d in got) - (b - a)) < 1e-6


def test_segments_break_at_sentences():
    s = asr.segments(words("This is one. |0.4 This is another one, |0.1 with a comma. |1.5 Late"))
    assert [q["text"] for q in s] == ["This is one.", "This is another one, with a comma.", "Late"]


# ---- translation and tools on a transcript


def test_translation_from_the_agent(tmp_path):
    f = tmp_path / "a.wav"
    sf.write(f, np.zeros((SR * 6, 2), np.float32), SR)
    tx = asr.pack(words("Good morning everyone. |0.6 We start now."), "en", "test")
    r = run("translate_transcript", f, {"to": "Romanian", "segments": ["Bună dimineața tuturor.", "Începem acum."]}, tmp_path, tx)
    out = r.transcript
    assert out["lang"] == "ro" and out["translated_from"] == "en" and len(out["segments"]) == 2
    assert out["segments"][1]["t0"] == tx["segments"][1]["t0"]
    assert all(a["t1"] <= b["t0"] + 1e-6 for a, b in zip(out["words"], out["words"][1:]))
    with pytest.raises(UserError, match="1 translated segments for 2"):
        run("translate_transcript", f, {"to": "ro", "segments": ["x"]}, tmp_path, tx)


def test_split_like_keeps_every_word():
    t = "Astăzi vă arăt cum se montează un film, pas cu pas, fără grabă."
    p = tr.split_like(t, ["Today I show you how", "to edit a film,", "step by step, without hurry."])
    assert " ".join(p) == t and all(p)


def test_filler_ranges_do_not_touch_kept_words(tmp_path):
    f = tmp_path / "a.wav"
    sf.write(f, np.zeros((SR * 8, 2), np.float32), SR)
    tx = asr.pack(words("So, um, this is |1.6 the the end."), "en", "test")
    r = run("find_fillers", f, {}, tmp_path, tx)
    keep = [w for w in tx["words"] if w["text"] in ("this", "is", "end.")]
    for c in r.data["ranges"]:
        assert c["t1"] > c["t0"]
        assert all(c["t1"] <= w["t0"] + 1e-6 or c["t0"] >= w["t1"] - 1e-6 for w in keep)
    with pytest.raises(UserError, match="no transcript"):
        run("find_fillers", f, {}, tmp_path)


def test_speakers_follow_sentences():
    from framewright.ai._speech_speakers import assign

    w = words("I think this is fine. |0.5 Really? |0.4 Yes it is.")
    turns = [{"t0": 0, "t1": 1.75, "speaker": "A"}, {"t0": 0.95, "t1": 1.1, "speaker": "B"}, {"t0": 1.9, "t1": 2.6, "speaker": "B"}, {"t0": 2.7, "t1": 4, "speaker": "A"}]
    got = assign(w, turns)
    assert [q["speaker"] for q in got] == ["A"] * 5 + ["B"] + ["A"] * 3
    assert [q["speaker"] for q in asr.segments(got)] == ["A", "B", "A"]


# ---- sound


def drums(bpm: float, bars: int, off: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    sr, rng = bt.SR22, np.random.default_rng(0)
    b = 60 / bpm
    x = np.zeros(int((off + bars * 4 * b + 0.5) * sr), np.float32)
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    kick = np.sin(2 * np.pi * np.cumsum(50 + 110 * np.exp(-t / 0.03)) / sr) * np.exp(-t / 0.09)
    snare = rng.normal(size=n) * np.exp(-t / 0.05) * 0.5
    beats = off + np.arange(bars * 4) * b
    for i, q in enumerate(beats):
        a = int(q * sr)
        x[a : a + n] += (kick if i % 2 == 0 else snare)[: len(x) - a]
    return x * 0.5, beats


def test_onsets_are_on_the_hits():
    x, beats = drums(120, 4)
    c, fps = bt.onset_curve(x)
    got = np.array([t for t, s in bt.onsets(c, fps) if s > 0.2])
    assert all(np.min(np.abs(got - b)) < 0.012 for b in beats)


def test_key():
    sr = bt.SR22
    t = np.arange(sr * 2) / sr
    chord = lambda ns: sum(np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * k * t) / k for n in ns for k in (1, 2, 3))
    x = np.concatenate([chord(c) for c in ([55, 59, 62], [60, 64, 67], [50, 54, 57], [55, 59, 62])]).astype(np.float32) * 0.05
    assert bt.key_of(bt.chroma(x))["key"] == "G major"


@pytest.mark.parametrize("off", [3.21737, -2.5])
def test_sync_offset(tmp_path, off):
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(4)
    n = SR * 24
    x = sosfilt(butter(2, [150, 4000], "band", fs=SR, output="sos"), rng.normal(size=n)) * np.repeat(rng.uniform(0, 1, n // 4800) ** 3, 4800)
    x = (x / np.abs(x).max() * 0.7).astype(np.float32)
    k = round(off * SR)
    y = x[k:] if k >= 0 else np.concatenate([np.zeros(-k, np.float32), x])
    y = y[: SR * 18] * 0.4 + rng.normal(size=min(len(y), SR * 18)).astype(np.float32) * 0.003
    sf.write(tmp_path / "a.wav", x, SR)
    sf.write(tmp_path / "b.wav", y, SR)
    r = run("sync_offset", tmp_path / "a.wav", {"reference": str(tmp_path / "b.wav")}, tmp_path)
    assert abs(r.data["offset"] - k / SR) < 2 / SR and r.data["conf"] > 0.8


def test_sync_measures_clock_drift(tmp_path):
    rng = np.random.default_rng(5)
    n = SR * 150
    slow = np.repeat(rng.uniform(0, 1, n // 4800) ** 3, 4800)
    x = np.convolve(rng.normal(size=n) * slow, np.ones(8) / 8, "same").astype(np.float32)
    x *= 0.5 / np.abs(x).max()
    y = np.interp(np.arange(n) * (1 + 60e-6), np.arange(n), x).astype(np.float32)
    sf.write(tmp_path / "a.wav", x, SR)
    sf.write(tmp_path / "b.wav", y, SR)
    r = run("sync_offset", tmp_path / "a.wav", {"reference": str(tmp_path / "b.wav")}, tmp_path)
    assert abs(r.data["drift_ppm"] - 60) < 6 and abs(r.data["offset"]) < 0.001


def test_stft_round_trip_and_dereverb_length():
    x = np.random.default_rng(0).normal(size=SR * 3 + 77).astype(np.float32) * 0.1
    assert np.abs(studio.istft(studio.stft(x), len(x)) - x).max() < 1e-5
    assert studio.dereverb(x, 0.8, lambda f: None).shape == x.shape


def test_studio_chain_levels_and_alignment(tmp_path):
    rng = np.random.default_rng(2)
    t = np.arange(SR * 12) / SR
    voice = sum(np.sin(2 * np.pi * 140 * k * t + rng.uniform(0, 6)) / k for k in range(1, 30)) * (np.sin(2 * np.pi * 1.7 * t) > -0.3)
    voice = voice / np.abs(voice).max() * np.where(t < 6, 0.05, 0.4)
    f = tmp_path / "v.wav"
    sf.write(f, np.stack([voice, voice], 1).astype(np.float32), SR)
    r = run("enhance_speech", f, {"isolate": False}, tmp_path)
    y, sr = sf.read(r.assets[0].path)
    assert sr == SR and len(y) == len(voice)
    assert abs(r.data["after"]["lufs"] + 16) < 0.7 and r.data["after"]["true_peak_db"] <= -0.7
    lv = lambda a, b: 20 * np.log10(np.sqrt((y[int(a * SR) : int(b * SR)] ** 2).mean()))
    assert abs(lv(1, 5) - lv(7, 11)) < 9  # 18 dB apart before


@helper
def test_voice_isolate_removes_noise_and_stays_aligned(tmp_path):
    subprocess.run(["say", "-v", "Samantha", "-o", str(tmp_path / "s.wav"), "--data-format=LEF32@48000", "The quick brown fox jumps over the lazy dog, and then it sleeps in the sun."], check=True)
    v, _ = sf.read(tmp_path / "s.wav", dtype="float32")
    rng = np.random.default_rng(0)
    v = np.concatenate([np.zeros(SR // 2, np.float32), v, np.zeros(SR, np.float32)])
    noisy = v + rng.normal(size=len(v)).astype(np.float32) * 0.02
    f = tmp_path / "n.wav"
    sf.write(f, np.stack([noisy, noisy], 1), SR, subtype="FLOAT")
    for mode in ("high_quality", "voice"):
        r = run("voice_isolate", f, {"mode": mode}, tmp_path)
        y, _ = sf.read(r.assets[0].path, dtype="float32")
        assert len(y) == len(noisy)
        assert 20 * np.log10(np.sqrt((y[-SR // 2 :] ** 2).mean()) + 1e-9) < -55  # noise was at -34
        lag, _, _ = tools_audio._lag(y[:, 0].astype(float), v.astype(float), 0.0, (-200, 200))
        assert abs(lag) < 1


@helper
def test_classify_sounds_and_bad_label(tmp_path):
    subprocess.run(["say", "-v", "Samantha", "-o", str(tmp_path / "s.wav"), "--data-format=LEF32@48000", "This is a person talking for a few seconds about nothing in particular."], check=True)
    r = run("classify_sounds", tmp_path / "s.wav", {}, tmp_path)
    assert next(iter(r.data["seconds_per_sound"])) == "speech"
    with pytest.raises(UserError, match="Unknown sound"):
        run("classify_sounds", tmp_path / "s.wav", {"only": "lafter"}, tmp_path)


# ---- voices


def test_sentences_split_long_text():
    a, b = vo.sentences("Hello there. How are you?\n\nNew paragraph, " + "word " * 120 + "end.")
    assert a == ["Hello there.", "How are you?"] and len(b) > 1 and all(len(q) <= 281 for q in b)


# ---- with models


@heavy
def test_beats(tmp_path):
    x, beats = drums(124, 10)
    sf.write(tmp_path / "d.wav", x, bt.SR22)
    r = run("beat_detect", tmp_path / "d.wav", {}, tmp_path)
    got = np.array(r.sidecar["beats"])
    assert abs(r.data["bpm"] - 124) < 0.5
    assert np.mean([np.min(np.abs(got - b)) < 0.03 for b in beats]) > 0.9


@heavy
def test_transcribe_real_dialogue(tmp_path):
    r = run("transcribe", Path(__file__).parent.parent / "samples" / "tos_a.mov", {}, tmp_path)
    t = txt.plain(r.transcript["text"])
    assert r.transcript["lang"] == "en"
    for s in ("follow our passions", "freaked out by my robot hand", "having nightmares"):
        assert s in t
    ws = r.transcript["words"]
    assert all(a["t1"] <= b["t0"] + 1e-6 and w["text"] == w["text"].strip() for a, b, w in zip(ws, ws[1:], ws))


@heavy
def test_vocabulary_does_not_invent_names_in_real_dialogue(tmp_path):
    clip = Path(__file__).parent.parent / "samples" / "tos_a.mov"
    plain = run("transcribe", clip, {}, tmp_path).transcript["words"]
    named = run("transcribe", clip, {"vocabulary": ["Celia", "Thom"]}, tmp_path).transcript["words"]
    assert len(named) == len(plain)
    changed = [(a["text"], b["text"]) for a, b in zip(plain, named, strict=True) if a["text"] != b["text"]]
    assert all(txt.plain(b) in ("celia", "thom") and txt.sounds_like(a, b) > 0.6 for a, b in changed)
    assert sum(txt.plain(w["text"]) == "thom" for w in named if 17 < w["t0"] < 20.5) <= 1


