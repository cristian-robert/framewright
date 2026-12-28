"""Highlights of long recordings, edits built from a script, and repairs in the sound."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from framewright.ai import _story_match as sm
from framewright.ai import _story_pick as sp
from framewright.ai import registry as media
from framewright.ai._story_text import Lang, sentences, tidy_title
from framewright.audio import fx_spectral as spec
from framewright.audio import registry as reg
from framewright.audio.engine import AudioEngine
from framewright.audio.source import SR
from framewright.core import transcript as tx
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import AudioFx
from framewright.media.probe import probe
from framewright.media.shown import bare

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "tos_a.mov"

# ---- material

# "NAME: words"; |n is a pause of n seconds, *n is n seconds of laughter, >> marks a line that belongs in a short
EN = """
HOST: Welcome back to the show, and thanks for joining us on this grey morning. |0.8
HOST: We have a guest today who runs a bakery on the coast.
GUEST: Thank you, it is nice to be here. |0.6
HOST: So tell me a little about the place.
GUEST: It is a small shop with two ovens and a long counter. And we open at seven, more or less. Then the regulars come in and they take their usual table. |0.9
GUEST: The street outside is quiet for most of the year. In summer there are more people around. It depends on the weather, I suppose. |0.7
HOST: Right, that sounds lovely.
GUEST: It is, and we like it there. We had some repairs done in the spring, and the floor was changed as well. |1.4
>>HOST: Why did you nearly lose the bakery?
>>GUEST: Because I made one terrible mistake with the loan. I signed a contract for 80,000 euros and never read page nine. Nobody told me the interest could triple. In six months we lost everything we had saved in eleven years. My daughter found me crying in the flour room at four in the morning. That was the worst night of my life, and it was also the night I decided to fight. |1.5
HOST: And how was the winter after that?
GUEST: It was all right. We had the usual orders, and then some more towards the holidays. She helped me with the deliveries on some days. |0.8
GUEST: The van is old but it still runs. We take the coast road because the other one is closed. |0.7
HOST: Mhm, I see.
GUEST: And then there is the paperwork, which takes an afternoon or so. |1.1
HOST: Let's talk about the bread itself.
>>GUEST: Never trust a baker who says that good bread needs sugar. Real bread needs only four things: flour, water, salt and time. The secret is time. We let every loaf rest for thirty six hours, and most shops give it ninety minutes. That is why their bread hurts your stomach and ours does not. If you remember one thing today, remember that you are not allergic to bread, you are allergic to hurry. *2.5 |1.2
HOST: He told me the same before the show.
GUEST: They always ask about it, so I have the answer ready. |0.6
GUEST: We also do some cakes at the weekend. Those are my sister's recipes. It is mostly plum and apple, depending on what we get. |0.9
HOST: And the opening hours stay the same?
GUEST: Yes, more or less. We close a little earlier in January, and then it goes back to normal. |1.0
GUEST: The new counter came in last week, and it fits well enough. We moved the shelves a bit to the left. |1.3
>>HOST: What would you tell someone who wants to open a shop tomorrow?
>>GUEST: Don't quit your job on a Friday because of a dream you had on Thursday. Work in somebody else's kitchen for one year first. You will learn that ninety percent of the work is cleaning, and only ten percent is magic. Then ask yourself one question: would I still do this if nobody ever said thank you? If the answer is yes, open the door and never look back. |1.6
HOST: Good, good. Well, we are almost at the end.
GUEST: It went by quickly. |0.5
HOST: It did, and we still have the weather and the traffic to go through. So thank you for coming.
GUEST: Thanks for having me. |0.8
"""
RO = """
GAZDA: Bun venit înapoi la emisiune, și mulțumim că ne ascultați în dimineața asta. |0.8
GAZDA: Avem azi un invitat care ține o brutărie pe malul mării.
INVITAT: Mulțumesc, mă bucur să fiu aici. |0.6
GAZDA: Povestește-ne puțin despre loc.
INVITAT: E un magazin mic, cu două cuptoare și o tejghea lungă. Și deschidem pe la șapte, cam așa. Apoi vin clienții obișnuiți și își iau masa lor. |0.9
INVITAT: Strada e liniștită aproape tot anul. Vara e mai multă lume. Depinde de vreme, cred. |1.2
>>GAZDA: De ce era să pierzi brutăria?
>>INVITAT: Pentru că am făcut o greșeală teribilă cu împrumutul. Am semnat un contract de 80.000 de euro și nu am citit niciodată pagina nouă. Nimeni nu mi-a spus că dobânda se poate tripla. În șase luni am pierdut tot ce strânsesem în unsprezece ani. Fiica mea m-a găsit plângând în camera cu făină la patru dimineața. A fost cea mai grea noapte din viața mea, și tot atunci am hotărât să lupt. |1.5
GAZDA: Și cum a fost iarna după aceea?
INVITAT: A fost în regulă. Am avut comenzile obișnuite, și apoi încă ceva spre sărbători. Ea m-a ajutat cu livrările în unele zile. |0.8
INVITAT: Duba e veche, dar încă merge. O luăm pe drumul de coastă, că celălalt e închis. |0.7
GAZDA: Înțeleg.
INVITAT: Și mai sunt hârtiile, care durează o după-amiază. |1.1
GAZDA: Hai să vorbim despre pâine.
>>INVITAT: Niciodată să nu ai încredere într-un brutar care zice că pâinea bună are nevoie de zahăr. Pâinea adevărată are nevoie doar de patru lucruri: făină, apă, sare și timp. Secretul e timpul. Noi lăsăm fiecare pâine să stea treizeci și șase de ore, iar cele mai multe magazine îi dau nouăzeci de minute. De asta pâinea lor îți strică stomacul, iar a noastră nu. Dacă ții minte un singur lucru azi, ține minte că nu ești alergic la pâine, ești alergic la grabă. *2.5 |1.2
GAZDA: El mi-a spus același lucru înainte de emisiune.
INVITAT: Ei întreabă mereu, așa că am răspunsul pregătit. |0.6
INVITAT: Facem și niște prăjituri la sfârșit de săptămână. Astea sunt rețetele surorii mele. Mai mult cu prune și mere, după cum găsim. |0.9
GAZDA: Și programul rămâne la fel?
INVITAT: Da, cam la fel. Închidem puțin mai devreme în ianuarie, și apoi revine la normal. |1.3
GAZDA: Bine, bine. Suntem aproape la final.
INVITAT: A trecut repede. |0.5
GAZDA: Așa e, și mai avem vremea și traficul. Deci mulțumim că ai venit.
INVITAT: Mulțumesc și eu. |0.8
"""


def talk(text: str, seed: int = 0, t: float = 0.4) -> tuple[list[dict], list[dict], list[tuple[float, float]], float]:
    """(words, laughter, spans that belong in a short, length) of a conversation written as above."""
    rng = np.random.default_rng(seed)
    words: list[dict] = []
    laughs: list[dict] = []
    gold: list[tuple[float, float]] = []
    was = False
    for row in text.strip().splitlines():
        who, _, rest = row.removeprefix(">>").partition(": ")
        first = len(words)
        for w in rest.split():
            if w[0] == "|":
                t += float(w[1:])
            elif w[0] == "*":
                d = float(w[1:])
                laughs.append({"sound": "laughter", "t0": round(t + 0.15, 2), "t1": round(t + 0.15 + d, 2), "conf": 0.9})
                t += d + 0.3
            else:
                d = 0.09 + 0.055 * len(w) * rng.uniform(0.8, 1.2)
                words.append({"t0": round(t, 3), "t1": round(t + d, 3), "text": w, "conf": 0.95, "speaker": who})
                t += d + (rng.uniform(0.25, 0.55) if w[-1] in ".?!" else rng.uniform(0.08, 0.2) if w[-1] in ",:" else rng.uniform(0.0, 0.05))
        mark = row.startswith(">>")
        if mark:
            gold.append((gold.pop()[0] if was and rest and words[first - 1]["t1"] > words[first]["t0"] - 1 else words[first]["t0"], words[-1]["t1"]))
        was = mark
        t += 0.25
    return words, laughs, gold, t


def recording(path: Path, words: list[dict], laughs: list[dict], length: float) -> Path:
    """Room noise with a burst of sound for every word."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.0006, int(length * 16000)).astype(np.float32)
    for w in words:
        a, b = int(w["t0"] * 16000), int(w["t1"] * 16000)
        x[a:b] += (rng.normal(0, 0.05, b - a) * np.hanning(b - a) ** 0.3).astype(np.float32)
    for q in laughs:
        a, b = int(q["t0"] * 16000), int(q["t1"] * 16000)
        x[a:b] += rng.normal(0, 0.04, b - a).astype(np.float32)
    sf.write(path, x, 16000)
    return path


def inside_word(words: list[dict], t: float) -> bool:
    return any(w["t0"] + 1e-3 < t < w["t1"] - 1e-3 for w in words)


# ---- highlights


def highlights(path: Path, lang: str, words: list[dict], analysis: dict | None = None, **params) -> dict:
    t = media.get("find_highlights")
    job = media.Job(out=Path("."), transcript={"lang": lang, "words": words}, analysis=analysis or {})
    r = t.fn(job, bare(probe(path), "a test"), media.check_params(t, params))
    json.dumps(r.data), json.dumps(r.sidecar)
    return r.data


@pytest.mark.parametrize("lang,text", [("en", EN), ("ro", RO)])
def test_highlights_find_the_moments_a_person_would_pick(lang, text, tmp_path):
    for seed in range(3):
        words, laughs, gold, length = talk(text, seed)
        f = recording(tmp_path / f"{lang}{seed}.wav", words, laughs, length)
        got = highlights(f, lang, words, {"classify_sounds": {"ranges": laughs}}, count=5, min_length=12, max_length=45)["moments"]
        assert len(got) == 5
        for m, g in zip(got, sorted(got, key=lambda m: -m["score"])):
            assert m["score"] == g["score"]
        top = got[: len(gold)]
        for a, b in gold:  # each planted moment is among the first, nearly whole, with little around it
            best = max(top, key=lambda m: min(m["end"], b) - max(m["start"], a))
            shared = min(best["end"], b) - max(best["start"], a)
            assert shared > 0.6 * (b - a) and shared > 0.85 * (best["seconds"] - 3), (a, b, best)
        for m in got:
            assert 12 <= m["seconds"] <= 46.5
            assert not inside_word(words, m["start"]) and not inside_word(words, m["end"])
            assert m["why"] and set(m["parts"]) >= {"hook", "whole", "substance", "energy", "pace", "reaction", "exchange"}
            assert m["first_line"].split()[0] in {w["text"] for w in words}
        for m in top:
            assert not any("leans on" in w or "not finished" in w for w in m.get("watch", []))
        for a, b in zip(sorted(got, key=lambda m: m["start"]), sorted(got, key=lambda m: m["start"])[1:]):
            assert a["end"] <= b["start"] + 1e-6
        laugh = laughs[0]
        assert any(m["end"] >= laugh["t1"] for m in top), "the laugh belongs to the joke"


def test_highlights_follow_a_topic_and_say_when_it_never_comes_up(tmp_path):
    words, laughs, _, length = talk(EN)
    f = recording(tmp_path / "t.wav", words, laughs, length)
    got = highlights(f, "en", words, count=2, min_length=8, max_length=30, query="cakes, recipe")["moments"]
    assert "cakes" in " ".join(w["text"] for w in words if got[0]["start"] <= w["t0"] < got[0]["end"])
    assert any("cakes" in w for w in got[0]["why"])
    with pytest.raises(UserError, match="submarine"):
        highlights(f, "en", words, query="submarine")


def test_highlights_ask_for_a_transcript(tmp_path):
    f = recording(tmp_path / "x.wav", [], [], 3)
    t = media.get("find_highlights")
    with pytest.raises(UserError, match="no transcript.*(\n.*)*media_transcribe"):
        t.fn(media.Job(out=tmp_path), bare(probe(f), "a test"), media.check_params(t, {}))


def test_highlights_without_word_lists_or_punctuation(tmp_path):
    words, laughs, gold, length = talk(EN)
    bare = [{**w, "text": w["text"].lower().strip(".,?!:")} for w in words]
    for w in bare:
        w.pop("speaker")
    f = recording(tmp_path / "x.wav", words, laughs, length)
    d = highlights(f, "xx", bare, count=4, min_length=12, max_length=45)
    assert "read the first lines" in d["language"] and "diarize" in d["not_considered"]
    assert all(not inside_word(words, m[k]) for m in d["moments"] for k in ("start", "end"))


def test_two_hours_are_weighed_in_seconds():
    import time

    words: list[dict] = []
    t = 0.4
    for k in range(30):
        w, _, _, t = talk(EN, k, t)
        words += w
    assert t > 7000
    c = time.process_time()
    r = sp.Recording(words, sentences(words), Lang("en"), t, np.full(int(t / sp.HOP) + 1, -30.0), None, None, [])
    picks, _ = sp.pick(r, 6, 15, 60, lambda f: None)
    assert time.process_time() - c < 30
    assert len({r.said[m.i].text for m in picks}) >= 4, "the same story again and again is not a choice"


def test_openers_that_lean_on_the_sentence_before():
    def lean(text: str, lang: str) -> float:
        ws = [{"t0": i, "t1": i + 0.5, "text": w} for i, w in enumerate(text.split())]
        return Lang(lang).leaning(sentences(ws)[0])[0]

    for s in ("And so he left the room.", "Because it was late.", "But they never came.", "Um, he said no."):
        assert lean(s, "en") == 1, s
    for s in ("Pentru că era târziu.", "Și ea a plecat.", "Dar ei nu au venit."):
        assert lean(s, "ro") == 1, s
    for s in ("Why did he leave?", "This is how you bake bread.", "Money changes people.", "Which one is better?"):
        assert lean(s, "en") == 0, s
    assert lean("De ce a plecat?", "ro") == 0 and lean("Banii schimbă oamenii.", "ro") == 0
    assert tidy_title("So, um, and the secret of good bread, which nobody tells you about, is time and nothing else in the world.", Lang("en")) == "The secret of good bread, which nobody tells you about"


# ---- script to timeline


def bend(words: list[dict], seed: int, drop: float = 0.05, wrong: float = 0.2, um: float = 0.04) -> list[dict]:
    """A transcript as a tired recognizer writes it: letters wrong in one word of five, words missing, hesitations added."""
    rng = np.random.default_rng(seed)
    out = []
    for w in words:
        r, t = rng.random(), w["text"]
        if r < drop:
            continue
        if r < drop + wrong and len(t) > 3:
            k = int(rng.integers(1, len(t) - 1))
            t = t[:k] + str(rng.choice(list("aeioulnrst"))) + t[k + 1 :]
        out.append({**w, "text": t})
        if rng.random() < um:
            out.append({**w, "text": "um", "t0": w["t1"], "t1": w["t1"] + 0.001})
    return out


@pytest.mark.parametrize("lang,text", [("en", EN), ("ro", RO)])
def test_lines_are_found_despite_misheard_words(lang, text):
    words, _, _, _ = talk(text)
    lines, spans = [], []
    for s in sentences(words):
        if len(s.tokens) >= 4:
            lines.append(sm.Line(len(lines) + 1, s.text))
            spans.append((s.t0, s.t1))
    right = exact = total = 0
    for seed in range(4):
        speech = sm.Speech("a", bend(words, seed), 0)
        got = sm.choose(lines, [sm.find_takes(q, [speech]) for q in lines], 0.6)
        for t, (a, b) in zip(got, spans):
            total += 1
            right += bool(t) and min(t.t1, b) - max(t.t0, a) > 0.6 * (b - a)
            exact += bool(t) and abs(t.t0 - a) < 0.5 and abs(t.t1 - b) < 0.5
    assert right / total > 0.96 and exact / total > 0.88, (right / total, exact / total)


def test_lines_that_were_never_said_are_not_found():
    en, ro = talk(EN)[0], talk(RO)[0]
    for script, said in ((en, ro), (ro, en)):
        speech = [sm.Speech("a", said, 0)]
        for s in sentences(script):
            if len(s.tokens) >= 4:
                assert not [t for t in sm.find_takes(sm.Line(1, s.text), speech) if t.score >= 0.6], s.text


def shoot(rows: list[str]) -> tuple[list[dict], float]:
    w, _, _, t = talk("\n".join(f"A: {r}" for r in rows))
    for q in w:
        q.pop("speaker")
    return w, t


TAKES = [
    "The first thing you need |0.4", "The first thing you need to know is that light is free. |1.0",  # false start, then complete
    "Okay, once more. |0.8", "The first thing you need to know is that light is free. |1.2",  # later and just as good
    "Put your camera next to a window. Turn off every lamp in the room. |1.2",  # two lines in one go
    "Then look at the, um, at the shadows on the on the face. |0.9", "Then look at the shadows on the face. |0.9", "Then look at the shad |1.0",  # clean one in the middle
    "That's it. |1.0", "I need some water. |1.0", "That's it. |1.0", "Go and take a great picture tomorrow. |1.0", "That's it. |0.5",
]  # fmt: skip
SCRIPT = ["The first thing you need to know is that light is free.", "Put your camera next to a window.", "Turn off every lamp in the room.", "Then look at the shadows on the face.", "Subscribe to the channel for more.", "Go and take a great picture tomorrow.", "That's it."]


@pytest.fixture
def shot(run, engine, project, tmp_path):
    p, _, _ = project
    words, length = shoot(TAKES)
    f = recording(tmp_path / "takes.wav", words, [], length)
    a = run("media_import", project=p, paths=[str(f)]).data["assets"][0].split()[0]
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": words})
    return p, a, words


def test_script_takes_the_latest_complete_take(run, engine, shot):
    p, a, words = shot
    r = run("edit", project=p, ops=[{"op": "assemble_script", "script": SCRIPT, "assets": [a], "alternatives": 2}]).data
    res = r["results"]
    rows = {q["line"]: q for q in res["takes_used"]}
    assert set(rows) == {1, 2, 3, 4, 6, 7} and [q["line"] for q in res["not_found"]] == [5]
    said = lambda t0: " ".join(w["text"] for w in words if t0 - 0.01 <= w["t0"] < t0 + 1.2)  # noqa: E731
    start = {n: float(q["from"].split()[1].split("-")[0]) for n, q in rows.items()}
    firsts = [w["t0"] for w in words if w["text"] == "The"]
    assert start[1] == pytest.approx(firsts[2], abs=0.01) and "latest" in rows[1]["why"] and "1 broken off" in rows[1]["why"]
    assert said(start[4]).startswith("Then look at the shadows") and rows[4]["score"] == 1
    lasts = [w["t0"] for w in words if w["text"] == "That's"]
    assert start[7] == pytest.approx(lasts[2], abs=0.01)
    seq = engine.store(p).doc.seq()
    voice = next(t for t in seq.tracks if t.bus == "dialogue")
    cs = voice.clips
    assert [c.name for c in cs] == [f"Line {n}" for n in (1, 2, 3, 4, 6, 7)]
    for c, d in zip(cs, cs[1:]):
        assert d.start == pytest.approx(c.end, abs=1e-4)
    assert cs[2].src_in == pytest.approx(cs[1].src_in + cs[1].duration, abs=1e-4), "lines said in one go play through"
    for c in cs:
        assert not inside_word(words, c.src_in) and not inside_word(words, c.src_in + c.duration), c.name
        assert c.duration * 30 == pytest.approx(round(c.duration * 30), abs=1e-3)
    heard = " ".join(w.text for w in tx.timeline_words(engine.store(p).doc, seq))
    assert heard == " ".join(s for n, s in enumerate(SCRIPT, 1) if n != 5), "nothing else is heard, disabled takes included"
    spare = [c for t in seq.tracks if t.id in res["alternatives_on"] for c in t.clips]
    assert spare and not any(c.enabled for c in spare) and seq.end() == pytest.approx(cs[-1].end)
    assert [m.kind for m in seq.markers] == ["todo"] and seq.markers[0].note == SCRIPT[4]
    assert any("1 of 7 lines" in w for w in r["warnings"])


@pytest.mark.parametrize("fps", [24, 25, 30000 / 1001, 30, 60])
def test_cuts_stay_in_the_pause_on_every_frame_grid(fps):
    from framewright.ops.story import _cut

    rng = np.random.default_rng(0)
    for tight, most in ((False, 1e-5), (True, 0.5 / fps + 1e-5)):  # between words with no pause a cut can be off by half a frame
        for _ in range(3000):
            a = rng.uniform(1, 50)
            b = a + rng.uniform(0.3, 8)
            gap = rng.uniform(0, 0.04, 2) if tight else rng.uniform(0.05, 1.0, 2)
            s, d = _cut(a, b, a - gap[0], b + gap[1], 0.3, fps)
            assert abs(d * fps - round(d * fps)) < 1e-6
            assert max(a - gap[0] - s, s - a, b - s - d, s + d - b - gap[1]) <= most


def test_a_take_can_be_picked_by_hand(run, engine, shot):
    p, a, words = shot
    r = run("edit", project=p, dry_run=True, ops=[{"op": "assemble_script", "script": SCRIPT[0], "assets": a}]).data["results"]
    n = next(q.split(":")[0] for q in r["takes_used"][0]["takes"] if "(used)" not in q)
    assert not any(t.clips for t in engine.store(p).doc.seq().tracks)
    r = run("edit", project=p, ops=[{"op": "assemble_script", "script": SCRIPT[0], "assets": a, "pick": {"1": int(n)}}]).data["results"]
    assert r["takes_used"][0]["why"] == "your pick"
    firsts = [w["t0"] for w in words if w["text"] == "The"]
    assert float(r["takes_used"][0]["from"].split()[1].split("-")[0]) < firsts[2] - 1
    with pytest.raises(UserError, match="does not exist"):
        run("edit", project=p, ops=[{"op": "assemble_script", "script": SCRIPT[0], "assets": a, "pick": {"1": 9}}])


def test_script_reports_what_differs_and_refuses_strangers(run, shot):
    p, a, _ = shot
    r = run("edit", project=p, ops=[{"op": "assemble_script", "script": "# Intro\nANNA: Put your phone next to a big window (smiles).\n[music]", "assets": a}]).data["results"]
    row = r["takes_used"][0]
    assert row["missing"] == ["phone", "big"] and row["extra"] == ["camera"] and row["line"] in r["check"]
    assert row["heard"].startswith("Put your camera") and r["skipped"] == ["# Intro", "[music]"]
    with pytest.raises(UserError, match="None of the lines"):
        run("edit", project=p, ops=[{"op": "assemble_script", "script": ["Quantum chromodynamics explains gluons."], "assets": a}])


def test_script_needs_transcripts(run, project):
    p, a, _ = project
    with pytest.raises(UserError, match="transcript"):
        run("edit", project=p, ops=[{"op": "assemble_script", "script": "Hello there."}])
    with pytest.raises(UserError, match="media_transcribe"):
        run("edit", project=p, ops=[{"op": "assemble_script", "script": "Hello there.", "assets": [a]}])


def test_script_formats():
    lines, left = sm.script_lines("INT. KITCHEN - DAY\nAna: Bună, ce faci?\nWarning: this stays whole.\n1. First point.\n---\n(she laughs)", {"Ana"})
    assert [(q.text, q.speaker) for q in lines] == [("Bună, ce faci?", "Ana"), ("Warning: this stays whole.", None), ("First point.", None)] and len(left) == 3
    lines, _ = sm.script_lines("One sentence here. Another one there? Și încă una.", set())
    assert len(lines) == 3


# ---- repairs in the sound


def room(seconds: float, seed: int = 0) -> np.ndarray:
    """Pink room tone with a steady hum and a whistle in it, stereo."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = signal.lfilter([0.05, -0.096, 0.0506, -0.0044], [1, -2.4949, 2.0172, -0.5222], rng.standard_normal((n, 2)), axis=0)
    t = np.arange(n) / SR
    return (0.01 * x / x.std() + (0.02 * np.sin(2 * np.pi * 100 * t) + 0.012 * np.sin(2 * np.pi * 1234.5 * t))[:, None]).astype(np.float32)


def tone_at(x: np.ndarray, f: float, a: float, b: float) -> float:
    s = x[int(a * SR) : int(b * SR)].mean(1)
    w = np.hanning(len(s))
    return 20 * np.log10(abs((s * w * np.exp(-2j * np.pi * f * np.arange(len(s)) / SR)).sum()) / w.sum() * 2 + 1e-9)


def ring(x: np.ndarray, f: float, a: float, b: float, level: float = 0.2) -> np.ndarray:
    i, j = int(a * SR), int(b * SR)
    t = np.arange(j - i) / SR
    y = x.copy()
    y[i:j] += (level * np.sin(2 * np.pi * f * t) * np.minimum(1, np.minimum(t, t[::-1]) / 0.004))[:, None].astype(np.float32)
    return y


def heal(x: np.ndarray, a: float, b: float, f0: float, f1: float, **k) -> np.ndarray:
    box = {"kf": [{"t": a, "v": 0}, {"t": b, "v": 1}]}
    return reg.apply_chain(x, SR, [AudioFx(type="spectral_repair", params={"box": box, "f0": f0, "f1": f1, **k})], EvalCtx(t=0, dur=len(x) / SR))


def welch(x: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    return signal.welch(x[int(a * SR) : int(b * SR)].mean(1), SR, nperseg=4096)


def test_a_ring_is_gone_and_the_rest_is_untouched():
    clean = room(6)
    x = ring(clean, 2000, 2.5, 2.9)
    y = heal(x, 2.48, 2.92, 1700, 2300)
    assert tone_at(x, 2000, 2.5, 2.9) - tone_at(y, 2000, 2.5, 2.9) > 45
    i, j = round(2.48 * SR), round(2.92 * SR)
    assert np.array_equal(y[: i - 2], x[: i - 2]) and np.array_equal(y[j + 2 :], x[j + 2 :]), "outside the box in time not one bit changes"
    f, was = welch(clean, 2.5, 2.9)
    _, now = welch(y, 2.5, 2.9)
    off = 10 * np.log10(now / was)
    assert np.abs(off[(f < 1500) | ((f > 2600) & (f < 15000))]).max() < 0.5, "outside the box in frequency"
    band = (f > 1750) & (f < 2250)
    assert abs(10 * np.log10(now[band].mean() / was[band].mean())) < 2.5, "the hole is filled to the level of the room"
    half = heal(x, 2.48, 2.92, 1700, 2300, strength=0.7)
    assert tone_at(x, 2000, 2.55, 2.85) - tone_at(half, 2000, 2.55, 2.85) == pytest.approx(10.5, abs=1.0)


@pytest.mark.parametrize("length", [0.03, 0.15, 0.6])
def test_a_cough_over_a_hum_leaves_no_hole_and_no_click(length):
    clean = room(6)
    rng = np.random.default_rng(5)
    n = int(length * SR)
    cough = signal.sosfilt(signal.butter(2, [250, 6000], "bp", fs=SR, output="sos"), rng.standard_normal(n)) * np.hanning(n) ** 0.5
    x = clean.copy()
    x[3 * SR : 3 * SR + n] += (0.25 * cough / np.abs(cough).max())[:, None].astype(np.float32)
    a, b = 2.98, 3.02 + length
    y = heal(x, a, b, 20, 20000)
    level = lambda q, t: 20 * np.log10(np.sqrt((q[int(t * SR) : int((t + 0.03) * SR)] ** 2).mean()))  # noqa: E731
    want = level(clean, 2.0)
    assert all(abs(level(y, t) - want) < 3 for t in np.arange(a - 0.06, b + 0.03, 0.01))
    for f in (100, 1234.5):  # the hum and the whistle go through
        assert abs(tone_at(y, f, a - 0.15, b + 0.15) - tone_at(clean, f, a - 0.15, b + 0.15)) < 2
    jump = np.abs(np.diff(y, n=2, axis=0)).max(1)
    assert jump[int((a - 0.01) * SR) : int((b + 0.01) * SR)].max() < 1.3 * jump[SR : int(2.5 * SR)].max()
    m = y.mean(1)
    assert np.corrcoef(y[int(a * SR) : int(b * SR)].T)[0, 1] == pytest.approx(np.corrcoef(clean[SR : 3 * SR].T)[0, 1], abs=0.25) and np.isfinite(m).all()


def test_boxes_at_the_ends_and_odd_sizes():
    x = room(1)
    for a, b in ((-0.2, 0.1), (0.95, 1.4), (-1, 3), (0.5, 0.505), (0.2, 0.2001)):
        y = spec.heal(x, SR, (a * SR, b * SR), 500, 4000)
        assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y).max() < 2 * np.abs(x).max()
    assert np.array_equal(spec.heal(x, SR, (0, SR), 500, 500), x)
    got = spec.box_of(np.interp(np.arange(3 * SR), [SR * 1.2345, SR * 1.5], [0, 1]).astype(np.float32), SR)
    assert got and abs(got[0] - 1.2345 * SR) < 3 and abs(got[1] - 1.5 * SR) < 3


@pytest.fixture
def ringing(run, project, tmp_path):
    p, _, _ = project
    x = ring(room(8, 2), 2000, 3.0, 3.4)
    sf.write(tmp_path / "ring.wav", x, SR, subtype="FLOAT")
    a = run("media_import", project=p, paths=[str(tmp_path / "ring.wav")]).data["assets"][0].split()[0]
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "at": 1, "src_in": 0.5}]).data
    return p, r["results"]["clip"]


def heard(engine, p: str) -> np.ndarray:
    st = engine.store(p)
    return AudioEngine(st.doc).mix(st.doc.seq(), master=False).master


def test_repair_stays_with_the_clip(run, engine, ringing):
    p, c = ringing
    before = heard(engine, p)  # the ring is at 3.5 to 3.9 on the timeline
    r = run("edit", project=p, ops=[{"op": "repair_sound", "t0": 3.48, "t1": 3.92, "f0": 1700, "f1": 2300}]).data
    d = r["results"]["repaired"][0]
    assert d["clip"] == c and d["was_db"] - d["now_db"] > 20 and abs(d["now_db"] - d["around_db"]) < 3 and "warnings" not in r
    after = heard(engine, p)
    assert tone_at(before, 2000, 3.5, 3.9) - tone_at(after, 2000, 3.5, 3.9) > 40
    i, j = int(3.47 * SR), int(3.93 * SR)
    assert np.array_equal(before[:i], after[:i]) and np.array_equal(before[j:], after[j:])
    clean = tone_at(after, 2000, 3.5, 3.9)
    steps = [
        ({"op": "trim", "clip": c, "start": 2.2, "ripple": False}, 0.0), ({"op": "split", "at": [5]}, 0.0), ({"op": "move", "clip": c, "by": 1, "mode": "overwrite"}, 1.0),
        ({"op": "trim", "clip": c, "end": 5.4, "ripple": False}, 1.0),
    ]  # fmt: skip
    for o, shift in steps:
        run("edit", project=p, ops=[o])
        now = heard(engine, p)
        assert tone_at(now, 2000, 3.5 + shift, 3.9 + shift) < clean + 6, o
    run("edit", project=p, ops=[{"op": "split", "at": [4.7], "clip": c}])  # right through the box
    now = heard(engine, p)
    assert tone_at(now, 2000, 4.5, 4.9) < clean + 12
    run("project_history", project=p, action="undo")
    run("edit", project=p, ops=[{"op": "speed", "clip": c, "speed": 2, "keep_pitch": True}])
    q = next(q for t in engine.store(p).doc.seq().tracks for q in t.clips if q.id == c)
    at = q.start + (4.5 - 3.2) / 2
    assert tone_at(heard(engine, p), 2000, at, at + 0.2) < clean + 12


def test_repair_finds_the_frequencies_and_says_when_the_box_is_too_small(run, ringing):
    p, _ = ringing
    r = run("edit", project=p, ops=[{"op": "repair_sound", "t0": 3.48, "t1": 3.92}]).data
    lo, hi = r["results"]["repaired"][0]["hz"]
    assert 1500 < lo < 1980 and 2020 < hi < 2600
    run("project_history", project=p, action="undo")
    r = run("edit", project=p, ops=[{"op": "repair_sound", "t0": 3.6, "t1": 3.92, "f0": 1700, "f1": 2300}]).data
    assert any("starts before t0" in w for w in r["warnings"]) and not any("goes on after" in w for w in r["warnings"])
    run("project_history", project=p, action="undo")
    for bad, why in (({"t0": 5.5, "t1": 5.8}, "stands out"), ({"t0": 3, "t1": 2}, "ms long"), ({"t0": 30, "t1": 31}, "No sound"), ({"t0": 1.5, "t1": 1.8, "f0": 900, "f1": 700}, "empty"), ({"t0": 1, "t1": 2, "strength": 3}, "strength")):
        with pytest.raises(UserError, match=why):
            run("edit", project=p, ops=[{"op": "repair_sound", **bad}])


def test_repair_keeps_the_voice_beside_it():
    """A ring over film dialogue: the words around it and the frequencies beside it stay."""
    from framewright.audio.source import as_float, load

    film = as_float(load(probe(SAMPLE)))[: 10 * SR].copy()
    x = ring(film, 3000, 2.3, 2.7, 0.15)
    y = heal(x, 2.28, 2.72, 2700, 3300)
    assert tone_at(x, 3000, 2.3, 2.7) - tone_at(y, 3000, 2.3, 2.7) > 35
    f, was = welch(film, 2.28, 2.72)
    _, now = welch(y, 2.28, 2.72)
    voice = (f > 90) & (f < 2300)
    assert np.abs(10 * np.log10(now[voice] / was[voice])).max() < 1


# ---- with the real recognizer


@pytest.mark.skipif(not os.environ.get("FRAMEWRIGHT_MODEL_TESTS"), reason="set FRAMEWRIGHT_MODEL_TESTS=1 to load models")
def test_film_dialogue_end_to_end(run, engine, project):
    p, _, _ = project
    a = run("media_import", project=p, paths=[str(SAMPLE)]).data["assets"][0].split()[0]
    run("media_transcribe", project=p, assets=[a], wait=900)
    words = tx.load(engine.store(p).doc, a)["words"]
    m = run("media_tool", project=p, tool="find_highlights", asset=a, params={"count": 2, "min_length": 5, "max_length": 20}, wait=600).data["moments"]
    assert m[0]["title"].startswith("Why don't you just admit") and all(not inside_word(words, q[k]) for q in m for k in ("start", "end"))
    script = ["We're done.", "We have to follow our passions, Selia.", "Why won't you admit you are freaked out by my robothand?", "This is pretty freaky.", "It rained all night in Paris."]
    r = run("edit", project=p, ops=[{"op": "assemble_script", "script": script, "assets": a}]).data["results"]
    assert [q["line"] for q in r["takes_used"]] == [1, 2, 3, 4] and [q["line"] for q in r["not_found"]] == [5]
    for c in next(t for t in engine.store(p).doc.seq().tracks if t.id == "v1").clips:
        assert not inside_word(words, c.src_in) and not inside_word(words, c.src_in + c.duration)
