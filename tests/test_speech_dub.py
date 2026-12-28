"""Dubbing: sentences and their time, fitting lines, casting voices, and the new timeline (with a stand-in voice, no models)."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from framewright.ai import _speech_dub as db
from framewright.core.errors import UserError

SR = 48000


def words(text: str, t: float = 0.0, step: float = 0.3, speaker: str | None = None) -> list[dict]:
    out = []
    for w in text.split():
        if w.startswith("|"):
            t += float(w[1:])
            continue
        out.append({"t0": round(t, 3), "t1": round(t + step - 0.04, 3), "text": w, **({"speaker": speaker} if speaker else {})})
        t += step
    return out


def test_sentences_and_slots():
    ss = db.sentences(words("We built an app. |0.4 It sells old things. |2 Try it today."), 12.0)
    assert [s.text for s in ss] == ["We built an app.", "It sells old things.", "Try it today."]
    assert ss[0].limit == pytest.approx(ss[1].t0 - db.GAP)
    assert ss[1].limit == pytest.approx(min(ss[1].t1 + 2.5, ss[2].t0 - db.GAP))
    assert ss[2].limit <= 12.0
    # a speaker change always starts a line, and people may talk over each other
    a, b = words("Do you like it?", 0, speaker="S1"), words("Yes I do.", 1.0, speaker="S2")
    got = db.sentences(sorted(a + b, key=lambda w: w["t0"]), 5)
    assert {s.speaker for s in got} == {"S1", "S2"}
    # the last word of a sentence is not said by somebody else
    c = words("Oh, put it on our", 0, speaker="S1") + words("tongue! We're done!", 1.6, speaker="S3")
    assert [(s.speaker, s.text) for s in db.sentences(c, 5)] == [("S1", "Oh, put it on our tongue!"), ("S3", "We're done!")]


def test_speed_follows_the_original_within_natural_limits():
    s = db.Sentence(1.0, 3.0, "x", limit=3.4)
    assert db.speed_for(2.0, s) == 1.0  # as long as the original
    assert db.speed_for(1.0, s) == db.SLOWEST  # much shorter: a little slower, never dragging
    assert db.speed_for(2.3, s) == 1.0  # the pause after it takes the rest
    assert 1.0 < db.speed_for(2.7, s) < db.NATURAL
    assert db.speed_for(9.0, s) == db.NATURAL


def test_lines_wait_for_each_other():
    ss = [db.Sentence(0, 2, "a", limit=2.1), db.Sentence(2.2, 4, "b", limit=5), db.Sentence(6, 7, "c", limit=8)]
    p = db.schedule(ss, [2.6, 1.5, 1.0], [1, 1, 1])
    assert p[0].over == pytest.approx(0.5) and p[1].start == pytest.approx(2.7) and p[1].late == pytest.approx(0.5)
    assert p[2].start == 6 and p[2].late == 0
    # two people at once stay at once
    ss = [db.Sentence(0, 3, "a", "S1", 3), db.Sentence(2, 4, "b", "S2", 5)]
    assert db.schedule(ss, [3, 2], [1, 1])[1].start == 2


def test_casting():
    vs = [{"id": f"x:{g}{i}", "gender": n} for g, n in (("F", "female"), ("M", "male")) for i in range(2)]
    got = db.cast({"S1": "female", "S2": "male", "S3": "male", "S4": None}, vs, vs[0])
    assert got == {"S1": "x:F0", "S2": "x:M0", "S3": "x:M1", "S4": "x:F1"}
    assert db.cast({"S1": "female", "S2": "female"}, vs, vs[0], {"S2": "x:F0"}) == {"S2": "x:F0", "S1": "x:F1"}


def test_a_doubtful_speaker_differs_from_the_clear_one():
    sure, doubt = ("female", 210.0, True), ("female", 230.0, False)
    assert db.settle({"S1": doubt, "S2": sure}) == {"S1": "male", "S2": "female"}
    assert db.settle({"S1": doubt}) == {"S1": "female"}
    assert db.settle({"S1": sure, "S2": ("male", 110.0, True), "S3": doubt})["S3"] == "female"
    assert db.settle({"S1": sure, "S2": sure, "S3": (None, None, False)}) == {"S1": "female", "S2": "female", "S3": None}


def test_shorter_wording():
    assert db.tighter("Well, this is actually a very good app.", "en")[0] == "This is a good app."
    assert "De fapt" not in db.tighter("De fapt, aplicația este foarte bună.", "ro")[0]
    assert db.tighter("Bună ziua.", "ro") == []
    assert db.characters(2.0, "x" * 30, 3.0) == 20


# ---- the timeline, with a voice made of noise


@pytest.fixture
def stand_in(eleven, monkeypatch):
    """The stand-in ElevenLabs, a translator with a phrase book, and a separator that knows the answer."""
    from framewright.ai import _speech_translate as tr
    from framewright.server import dubbing

    monkeypatch.setattr(db, "kind", lambda x: ("female", 200.0, True))
    monkeypatch.setattr(tr, "translate", lambda segs, src, dst, tell: [BOOK.get(s["text"], s["text"] + " (ro)") for s in segs])

    monkeypatch.setattr(tr, "shorten", lambda text, lang, limit: text[:limit].strip())

    def separate(folder, doc, c, x, tell, cancelled):
        from framewright.audio.source import write_wav

        f = folder / f"bed-{len(x)}.wav"
        write_wav(f, x * 0.1)
        return x * 0.9, str(f)

    monkeypatch.setattr(dubbing, "_separate", separate)
    return eleven


BOOK = {"We built an app.": "Am făcut o aplicație.", "It sells old things.": "Vinde lucruri vechi.", "Try it.": "Încearcă aplicația noastră chiar acum, e gratuită și merge pe orice telefon."}


@pytest.fixture
def talk(run, engine, tmp_path):
    from framewright.core import transcript as tx

    n = SR * 8
    x = np.random.default_rng(0).normal(size=n).astype(np.float32) * 0.1
    sf.write(tmp_path / "talk.wav", np.stack([x, x], 1), SR)
    p = run("project_create", name="dub me", format="320x180").data["project"]
    a = run("media_import", project=p, paths=[str(tmp_path / "talk.wav")]).data["assets"][0].split()[0]
    ws = words("We built an app. |0.4 It sells old things. |0.6 Try it.")
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": [{**w, "conf": 1.0} for w in ws]})
    run("edit", project=p, ops=[{"op": "add_track", "type": "audio", "id": "vo", "bus": "dialogue"}, {"op": "add", "asset": a, "track": "vo", "at": 0, "duration": 5}, {"op": "captions", "style": "clean", "keywords": ["app"]}])
    return p, a


def test_a_sequence_is_dubbed_beside_the_original(run, engine, talk, stand_in):
    from framewright.core import transcript as tx

    p, a = talk
    before = engine.store(p).doc.seq("main").model_dump_json()
    d = run("dub", project=p, to="ro", speakers=1).data
    doc = engine.store(p).doc
    assert doc.seq("main").model_dump_json() == before and doc.active == "main"
    new = doc.seq(d["sequence"])
    assert d["sequence"] == "main-ro"
    assert [c.audio.mute for t in new.tracks for c in t.clips if c.asset == a] == [True]
    booth = next(t for t in new.tracks if t.bus == "dialogue" and t.id.startswith("dub"))
    assert len(booth.clips) == 3 and booth.clips[0].start == 0
    assert next(t for t in new.tracks if t.bus == "ambience").clips[0].duration == pytest.approx(5, abs=0.01)
    heard = " ".join(w.text for w in tx.timeline_words(doc, new))
    assert heard.startswith("Am făcut o aplicație. Vinde lucruri vechi. Încearcă")
    cap = next(c for t in new.tracks for c in t.clips if c.kind == "captions")
    assert cap.captions.source == "timeline" and cap.captions.lang is None and cap.captions.keywords == []
    # the last line has 76 letters for a few seconds: it is hurried on this Mac, named, and a shorter wording is offered
    bad = d["does_not_fit_well"]
    assert [x["n"] for x in bad] == [2] and len(bad[0]["shorter"]) <= bad[0]["max_characters"] < len(BOOK["Try it."])
    assert d["lines"][2]["speed"] == db.FASTEST and all(db.SLOWEST - 0.01 <= q.get("speed", 1) <= db.FASTEST for q in d["lines"])
    assert booth.clips[2].duration == pytest.approx((len(BOOK["Try it."]) - 1) * 0.06 / 1.2 + 0.1, abs=0.06)
    assert [q["text"] for q in stand_in.spoken] == list(BOOK.values()) and stand_in.spoken[1]["previous_text"] == BOOK["We built an app."]
    assert d["characters"]["used"] == sum(map(len, BOOK.values())) and d["speakers"]["one voice"]["voice"].startswith("Ioana")
    ends = [c.end for c in booth.clips]
    assert all(e <= c.start + 1e-6 for e, c in zip(ends, booth.clips[1:]))


def test_own_lines_reuse_and_replace(run, engine, talk, stand_in):
    p, _ = talk
    plan = run("dub", project=p, to="ro", speakers=1, plan_only=True).data
    assert [q["text"] for q in plan["lines"]][:2] == ["Am făcut o aplicație.", "Vinde lucruri vechi."]
    assert plan["lines"][2]["fits"] is False and "main-ro" not in engine.store(p).doc.sequences
    assert stand_in.paid == 0 and plan["characters"]["would_use"] == sum(map(len, BOOK.values())) and "Nothing was generated" in plan["next"]
    run("dub", project=p, to="ro", speakers=1)
    stand_in.spoken.clear()
    d = run("dub", project=p, to="ro", speakers=1, lines={"2": "Încearc-o."}, replace=True).data
    assert d["sequence"] == "main-ro" and "does_not_fit_well" not in d
    assert [q["text"] for q in stand_in.spoken] == ["Încearc-o."] and d["characters"]["used"] == 10  # the other lines were kept
    order = [c.name.split(":")[0] for t in engine.store(p).doc.seq("main-ro").tracks if t.id.startswith("dub") for c in t.clips]
    assert order == ["0", "1", "2"]
    other = run("dub", project=p, to="ro", speakers=1, lines={"2": "Încearc-o."}, pronounce={"lucruri": "obiecte"}, replace=True).data
    assert [q["text"] for q in stand_in.spoken][1:] == ["Vinde obiecte vechi."] and other["lines"][1]["text"] == "Vinde lucruri vechi."
    assert run("dub", project=p, to="ro", speakers=1, lines=["Unu.", "", "Trei."]).data["silent"]["lines"] == [1]
    assert "main-ro-2" in engine.store(p).doc.sequences
    with pytest.raises(UserError, match="Got 1 lines for 3 sentences"):
        run("dub", project=p, to="ro", speakers=1, lines=["Unu."])
    with pytest.raises(UserError, match="no sentence 9"):
        run("dub", project=p, to="ro", speakers=1, lines={"9": "x"})


def test_captions_can_change_or_go(run, engine, talk, stand_in):
    p, _ = talk
    look = lambda sid: [c.captions.style for t in engine.store(p).doc.seq(sid).tracks for c in t.clips if c.kind == "captions"]
    assert look(run("dub", project=p, to="ro", speakers=1, captions="hormozi").data["sequence"]) == ["hormozi"]
    assert look(run("dub", project=p, to="ro", speakers=1, captions=False).data["sequence"]) == []
    assert look("main") == ["clean"]


def test_one_clip_only(run, engine, talk, stand_in):
    from framewright.core import transcript as tx

    p, a = talk
    r = run("edit", project=p, ops=[{"op": "add", "asset": a, "track": "vo", "at": 6, "duration": 5}]).data["results"]
    d = run("dub", project=p, to="ro", speakers=1, clip=r["clip"]).data
    doc = engine.store(p).doc
    heard = [w.text for w in tx.timeline_words(doc, doc.seq(d["sequence"])) if w.t0 < 6]
    assert " ".join(heard).startswith("We built an app.") and all(q["t0"] >= 6 for q in d["lines"])


def test_an_asset_gets_a_timeline_of_its_own(run, engine, talk, stand_in):
    p, a = talk
    from framewright.ai import _speech_models as models

    models.warm("a model", lambda: 1)
    d = run("dub", project=p, to="ro", asset=a, speakers=1, voices="Andrei").data
    assert not models._warm  # everything it loaded is out of memory again
    assert d["sequence"].startswith("talk-ro") and {q["voice"] for q in stand_in.spoken} == {"roAndrei000000000002"}
    with pytest.raises(UserError, match="already spoken in English"):
        run("dub", project=p, to="en", speakers=1)


def test_the_brand_list_reaches_the_voice(run, engine, talk, stand_in):
    p, _ = talk
    run("project_history", project=p, action="brand", value={"pronounce": {"plyro": "pliro", "ro": {"app": "ep"}}})
    b = run("project_history", project=p, action="brand", value={"pronounce": {"bluefoxship": "blu fox șip"}}).data["brand"]
    assert b["pronounce"] == {"plyro": "pliro", "ro": {"app": "ep"}, "bluefoxship": "blu fox șip"}
    d = run("dub", project=p, to="ro", speakers=1, lines=["Noi suntem plyro.", "Da.", "Nu."]).data
    assert "Noi suntem pliro." in {q["text"] for q in stand_in.spoken}
    assert d["lines"][0]["text"] == "Noi suntem plyro."
    assert run("project_history", project=p, action="brand", value={"pronounce": {"plyro": None}}).data["brand"]["pronounce"] == {"ro": {"app": "ep"}, "bluefoxship": "blu fox șip"}


def test_a_long_dub_needs_the_number_it_was_told(run, engine, talk, stand_in):
    p, _ = talk
    lines = ["Unu.", "Vezi " + "și mai departe " * 80, "Trei."]
    plan = run("dub", project=p, to="ro", speakers=1, lines=lines, plan_only=True).data
    need = plan["characters"]["would_use"]
    assert need > 1000 and f"spend={need}" in plan["next"]
    with pytest.raises(UserError) as e:
        run("dub", project=p, to="ro", speakers=1, lines=lines)
    assert f"spend={need}" in str(e.value) and stand_in.paid == 0 and "main-ro" not in engine.store(p).doc.sequences
    # it breaks at the last line: what was spoken stays, and only the rest is asked for
    stand_in.refuse = {2: (500, {"code": "internal_error", "message": "x"}, {})}
    with pytest.raises(UserError, match="Part 3 of 3") as e:
        run("dub", project=p, to="ro", speakers=1, lines=lines, spend=need)
    assert "costs 5 characters" in str(e.value) and "main-ro" not in engine.store(p).doc.sequences
    d = run("dub", project=p, to="ro", speakers=1, lines=lines).data
    assert d["characters"]["used"] == 5 and d["characters"]["paid_before"] == need - 5


def test_two_speakers_get_two_voices(run, engine, stand_in, tmp_path, monkeypatch):
    from framewright.core import transcript as tx

    x = np.random.default_rng(1).normal(size=SR * 6).astype(np.float32) * 0.1
    sf.write(tmp_path / "two.wav", np.stack([x, x], 1), SR)
    p = run("project_create", name="two people", format="320x180").data["project"]
    a = run("media_import", project=p, paths=[str(tmp_path / "two.wav")]).data["assets"][0].split()[0]
    ws = words("Do you like it?", 0, speaker="S1") + words("Yes I do.", 1.8, speaker="S2")
    tx.save(engine.store(p).doc, a, {"lang": "en", "words": [{**w, "conf": 1.0} for w in ws]})
    kinds = iter([("female", 210.0, True), ("male", 110.0, True)] * 3)
    monkeypatch.setattr(db, "kind", lambda x: next(kinds))
    d = run("dub", project=p, to="ro", asset=a, lines=["Îți place?", "Da, îmi place."]).data
    assert d["speakers"]["S1"]["voice"].startswith("Ioana") and d["speakers"]["S2"]["voice"].startswith("Andrei")
    assert [q["voice"] for q in stand_in.spoken] == ["roIoana0000000000001", "roAndrei000000000002"] and "previous_text" not in stand_in.spoken[1]
    # the voice the project keeps goes to the one it suits
    run("project_history", project=p, action="brand", value={"voices": {"ro": "Brian"}})
    plan = run("dub", project=p, to="ro", asset=a, lines=["Îți place?", "Da, îmi place."], plan_only=True).data
    assert plan["speakers"]["S1"]["voice"].startswith("Ioana") and plan["speakers"]["S2"]["voice"].startswith("Brian")


def test_no_key_stops_a_dub_before_any_work(run, talk, stand_in):
    from framewright.core import keys

    p, _ = talk
    keys.remove("elevenlabs", "main")
    with pytest.raises(UserError, match="no ElevenLabs key yet"):
        run("dub", project=p, to="ro")
