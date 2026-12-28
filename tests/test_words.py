"""Times given as spoken words, and edits that stay on their words when the voice changes."""

import json

import numpy as np
import pytest
import soundfile as sf

from framewright.core import spoken
from framewright.core import transcript as tx
from framewright.core.errors import UserError

ONE = "Noi o testăm pe a noastră: plyro."
TWO = "Testăm automat fiecare caz. Peste 39.000 de teste."


def speech(text, pace=0.3, gap=0.1, lead=0.05):
    """Words at an even pace, every fourth one after a short pause: (words, length)."""
    out, t = [], lead
    for i, w in enumerate(text.split()):
        t += 0.2 * (i % 4 == 3) * pace / 0.3
        out.append({"t0": round(t, 3), "t1": round(t + pace - gap, 3), "text": w})
        t += pace
    return out, round(t, 3)


@pytest.fixture
def talk(run, engine, project, tmp_path):
    """Two voice lines on the timeline (0.0 and 3.0), three shots on the main track, and helpers."""
    p, a, _ = project
    st = engine.store(p)

    class Talk:
        project, clip_asset, store = p, a, st

        def voice(self, name, text, **k):
            words, long = speech(text, **k)
            sf.write(tmp_path / f"{name}.wav", 0.1 * np.sin(np.arange(int(48000 * long)) / 48000 * 2 * np.pi * 200), 48000)
            aid = run("media_import", project=p, paths=[str(tmp_path / f"{name}.wav")], tags=["voice"]).data["assets"][0].split()[0]
            tx.save(st.doc, aid, {"lang": "ro", "words": words})
            return aid

        def edit(self, *ops, **k):
            return run("edit", project=p, ops=list(ops), **k).data

        def clip(self, name):
            return next(c for t in st.doc.seq().tracks for c in t.clips if c.name == name)

        def at(self):
            return {c.name: (round(c.start, 2), round(c.end, 2)) for t in st.doc.seq().tracks for c in t.clips}

        def word(self, v):
            return spoken.seq_time(st.doc, st.doc.seq(), v)

    t = Talk()
    t.one, t.two = t.voice("one", ONE), t.voice("two", TWO)
    t.edit({"op": "add_track", "type": "audio", "name": "Voice", "bus": "dialogue"}, {"op": "add", "asset": t.one, "track": "Voice", "at": 0, "name": "line 1"}, {"op": "add", "asset": t.two, "track": "Voice", "at": 3, "name": "line 2"})
    return t


def fr(t):
    return round(round(t * 30) / 30, 2)


# --------------------------------------------------------------------------- the syntax


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("@publish", ("publish", None, "start", 0)), ("@publish#2", ("publish", 2, "start", 0)), ("@publish.end", ("publish", None, "end", 0)), ("@publish#2.end+0.2", ("publish", 2, "end", 0.2)),
        ("@noi o testăm -3f", ("noi o testăm", None, "start", -0.1)), ("@covid-19", ("covid-19", None, "start", 0)), ("@publish-0.25", ("publish", None, "start", -0.25)), ("@39.000+ teste", ("39.000+ teste", None, "start", 0)),
        ("@bluefoxship.com.end +200ms", ("bluefoxship.com", None, "end", 0.2)),
    ],
)  # fmt: skip
def test_the_spelling_of_word_times(said, want):
    r = spoken.parse(said)
    assert (r.text, r.nth, r.edge, pytest.approx(r.off)) == want
    assert spoken.parse(spoken.show(r)) == spoken.parse(spoken.show(spoken.parse(spoken.show(r))))  # writes what it reads


def test_words_are_found_without_accents_and_across_gaps(talk):
    assert talk.word("@pe a noastra") == pytest.approx(talk.word("@pe")) and talk.word("@plyro.end") > talk.word("@plyro")
    assert talk.word("@TESTAM#2") == pytest.approx(3.05) and talk.word("@39 000") == talk.word("@39.000")
    assert talk.word("@plyro.end+0.5") == pytest.approx(talk.word("@plyro.end") + 0.5)


def test_errors_name_the_choices(talk):
    with pytest.raises(UserError, match="said 2 times") as e:
        talk.word("@testăm")
    assert "@testăm#1 at 0.65" in e.value.hint and "@testăm#2 at 3.05" in e.value.hint and "pe a noastră" in e.value.hint
    with pytest.raises(UserError, match="Nobody says 'automatt'") as e:
        talk.word("@automatt")
    assert "@automat at" in e.value.hint
    with pytest.raises(UserError, match="only|said 2 times"):
        talk.word("@testăm#3")
    with pytest.raises(UserError, match="Nobody says") as e:
        talk.word("@xylophone")
    assert "What is said" in e.value.hint


def test_without_a_transcript_the_answer_says_what_to_do(run, project):
    p, a, _ = project
    run("edit", project=p, ops=[{"op": "add", "asset": a, "src_out": 3}])
    with pytest.raises(UserError, match="no speech is known") as e:
        run("edit", project=p, ops=[{"op": "add", "text": "Hi", "at": "@hello", "duration": 1}])
    assert "media_transcribe" in e.value.hint


# --------------------------------------------------------------------------- in every operation


def test_operations_take_words(talk):
    a, w = talk.clip_asset, talk.word
    talk.edit(
        {"op": "add", "asset": a, "track": "v1", "at": 0, "duration": "@pe", "name": "A"},
        {"op": "add", "asset": a, "track": "v1", "at": "@pe", "duration": "@automat", "src_in": 3, "name": "B"},
        {"op": "add", "asset": a, "track": "v1", "at": "@automat", "duration": 2, "src_in": 6, "name": "C"},
        {"op": "add", "text": "39.000", "at": "@39.000", "duration": "@teste.end", "name": "T"},
        {"op": "marker", "at": ["@plyro", "@fiecare"], "name": "m"},
        {"op": "sound", "name": "pop", "at": "@caz", "align": "peak"},
        {"op": "zoom", "clip": "C", "to": 1.4, "start": "@fiecare", "end": "@caz.end"},
        {"op": "keyframe", "clip": "T", "field": "opacity", "keys": [[0, 0], ["@de", 1]]},
        {"op": "add", "text": "k", "at": 0, "duration": 5, "name": "K", "scale": {"from": 1, "to": 2, "start": "@automat", "end": "@caz"}},
    )
    got = talk.at()
    assert got["A"] == (0, fr(w("@pe"))) and got["B"] == (fr(w("@pe")), fr(w("@automat"))) and got["C"][0] == fr(w("@automat"))
    assert got["T"] == (fr(w("@39.000")), fr(w("@teste.end")))
    assert [round(m.t, 2) for m in talk.store.doc.seq().markers] == [fr(w("@plyro")), fr(w("@fiecare"))]
    c = talk.clip("C")
    ks = [k["t"] + c.start for k in c.transform.scale["kf"]]
    assert ks[0] == pytest.approx(w("@fiecare"), abs=0.002) and ks[-1] == pytest.approx(w("@caz.end"), abs=0.002) and len(ks) == 4
    assert talk.clip("T").start + talk.clip("T").opacity["kf"][1]["t"] == pytest.approx(w("@de"), abs=0.002)
    assert [k["t"] for k in talk.clip("K").transform.scale["kf"]] == pytest.approx([w("@automat"), w("@caz")], abs=0.002)
    # move, split, roll, trim, selectors, ranges
    talk.edit({"op": "move", "clip": "T", "at": "@peste"}, {"op": "split", "clip": "B", "at": "@plyro"}, {"op": "trim", "clip": "K", "end": "@39.000"}, {"op": "set", "clip": "at:@fiecare,track:v1", "opacity": 0.5})
    assert talk.at()["T"][0] == fr(w("@peste")) and talk.at()["K"][1] == fr(w("@39.000")) and talk.clip("C").opacity == 0.5
    assert sorted(round(c.start, 2) for c in talk.store.doc.seq().tracks[0].clips)[2] == fr(w("@plyro"))
    with pytest.raises(UserError, match="not on screen"):
        talk.edit({"op": "zoom", "clip": "A", "start": "@caz"})


def test_source_times_are_words_of_that_file(talk):
    talk.edit({"op": "add", "asset": talk.two, "track": "Voice", "at": 8, "src_in": "@peste", "src_out": "@teste.end", "name": "part"})
    ws = tx.load(talk.store.doc, talk.two)["words"]
    c = talk.clip("part")
    assert c.src_in == pytest.approx(next(w["t0"] for w in ws if w["text"] == "Peste")) and c.duration == pytest.approx(ws[-1]["t1"] - c.src_in, abs=0.02)
    with pytest.raises(UserError, match="no transcript"):
        talk.edit({"op": "add", "asset": talk.clip_asset, "at": 0, "src_in": "@peste", "track": "v2"})


def test_seeing_and_hearing_at_a_word(talk, run):
    talk.edit({"op": "add", "asset": talk.clip_asset, "track": "v1", "at": 0, "duration": 6})
    assert run("view", project=talk.project, times=["@plyro"]).data["times"] == [pytest.approx(talk.word("@plyro"), abs=0.001)]
    assert "range" in run("listen", project=talk.project, start="@pe", end="@plyro.end").data


# --------------------------------------------------------------------------- following


@pytest.fixture
def film(talk):
    """A film of three shots, a title, a sound, a zoom and a keyframe, all on words; music and a plain overlay go along."""
    a = talk.clip_asset
    talk.edit(
        {"op": "add", "asset": a, "track": "v1", "at": 0, "duration": "@pe", "name": "A"},
        {"op": "add", "asset": a, "track": "v1", "at": "@pe", "duration": "@automat", "src_in": 3, "name": "B"},
        {"op": "add", "asset": a, "track": "v1", "at": "@automat", "duration": "@teste.end+0.4", "src_in": 5, "name": "C"},
        {"op": "add", "text": "39.000", "at": "@39.000", "duration": "@teste.end", "name": "T"},
        {"op": "add", "text": "plain", "at": 1.5, "duration": 0.5, "name": "plain"},
        {"op": "sound", "name": "pop", "at": "@caz", "align": "peak"},
        {"op": "zoom", "clip": "C", "to": 1.4, "start": "@fiecare", "end": "@peste"},
        {"op": "marker", "at": "@fiecare", "name": "m"},
        {"op": "captions", "style": "clean"},
    )
    return talk


def on_words(talk):
    """Largest distance of a tied moment from its word, in frames."""
    seq = talk.store.doc.seq()
    words = spoken.heard(talk.store.doc, seq)
    return max(abs(q.pos - spoken.again(words, q.tie, 30, q.pos).t) for q in spoken.links(seq)) * 30


def test_a_faster_take_takes_every_edit_along(film):
    before = film.at()
    fast = film.voice("one fast", ONE, pace=0.22, gap=0.06)
    r = film.edit({"op": "replace", "clip": "line 1", "asset": fast})
    got = film.at()
    assert on_words(film) < 0.75
    assert got["line 1"][1] < before["line 1"][1] and got["line 2"][0] == pytest.approx(before["line 2"][0] - (before["line 1"][1] - got["line 1"][1]), abs=0.04)
    assert got["A"][1] == got["B"][0] == fr(film.word("@pe")) and got["B"][1] == got["C"][0] == fr(film.word("@automat"))
    assert film.clip("C").src_in == 5 and film.clip("line 1").retime.speed == 1  # another cut point, not another part of the shot; and no slowed-down voice
    assert got["Captions"][1] == pytest.approx(got["C"][1], abs=0.04) and got["plain"][0] < 1.5 and got["plain"][1] - got["plain"][0] == pytest.approx(0.5, abs=0.01)
    moved = r["followed_their_words"]["moved"]
    assert {(m.get("is"), m["what"]) for m in moved} >= {("B", "start"), ("C", "start"), ("39.000", "start"), ("SFX pop", "start"), ("C", "keyframes")}
    assert all(m["to"] - m["from"] == pytest.approx(m["by"], abs=0.011) for m in moved)
    film.store.undo()
    assert film.at() == before and on_words(film) < 0.75


def test_a_slower_take_stretches_the_shots_and_says_so(film):
    slow = film.voice("two slow", TWO, pace=0.8, gap=0.2)
    r = film.edit({"op": "replace", "clip": "line 2", "asset": slow})
    assert on_words(film) < 0.75
    assert film.clip("C").retime.speed < 1 and any("s of material" in n for n in r["followed_their_words"]["notes"])


def test_words_that_are_gone_are_named_and_come_back(film):
    before = film.at()
    r = film.edit({"op": "remove", "clip": "line 2"})
    assert any("lost their word" in w and "@39.000" in w for w in r["warnings"]) and film.at()["T"] == before["T"]
    r = film.edit({"op": "add", "asset": film.two, "track": "Voice", "at": 3.5, "name": "line 2"})
    assert film.at()["T"][0] == pytest.approx(before["T"][0] + 0.5, abs=0.04) and on_words(film) < 0.75
    other = film.voice("other", "Testăm automat orice caz. Peste 40.000 de teste.")
    r = film.edit({"op": "replace", "clip": "line 2", "asset": other})
    assert {q["word"] for q in film.edit({"op": "follow_words"})["results"]["lost"]} == {"@39.000", "@fiecare"}
    assert any("@39.000" in w for w in r["warnings"])


def test_moving_the_voice_moves_what_hangs_on_it(film):
    before = film.at()
    film.edit({"op": "move", "clip": "line 2", "by": 0.6})
    assert film.at()["T"][0] == pytest.approx(before["T"][0] + 0.6, abs=0.01) and film.at()["C"][0] == pytest.approx(before["C"][0] + 0.6, abs=0.01)
    assert film.at()["A"] == before["A"] and on_words(film) < 0.75


def test_cutting_words_out_of_the_voice(film):
    film.edit({"op": "cut_words", "phrase": "fiecare caz"})
    seq = film.store.doc.seq()
    words = spoken.heard(film.store.doc, seq)
    alive = [q for q in spoken.links(seq, keys=False) if spoken.again(words, q.tie, 30, q.pos)]
    assert len(alive) >= 5 and max(abs(q.pos - spoken.again(words, q.tie, 30, q.pos).t) for q in alive) * 30 < 0.75


def test_a_repeated_word_is_known_by_its_neighbours(film):
    film.edit({"op": "add", "text": "again", "at": "@testăm#2", "duration": 0.5, "name": "again"})
    film.edit({"op": "remove", "clip": "line 1"})  # now it is the only one, and still the one before "automat"
    assert film.at()["again"][0] == fr(film.word("@testăm")) and film.clip("again").ties["start"].at in ("@testăm", "@testăm#2")
    film.edit({"op": "follow_words"})
    assert film.clip("again").ties["start"].at == "@testăm"
    film.edit({"op": "add", "asset": film.one, "track": "Voice", "at": 0, "name": "line 1"}, {"op": "remove", "clip": "line 2"})
    r = film.edit({"op": "follow_words"})  # "testăm" is said once more, but in another sentence
    assert "@testăm" in str(r["results"]["lost"]) and film.at()["again"][0] == pytest.approx(3.05, abs=0.04)


def test_a_small_nudge_is_kept_and_a_plain_time_lets_go(film):
    film.edit({"op": "move", "clip": "T", "by": 0.2})
    assert film.clip("T").ties["start"].at == "@39.000 +0.2"
    film.edit({"op": "move", "clip": "line 2", "by": 0.5})
    assert film.at()["T"][0] == pytest.approx(fr(film.word("@39.000") + 0.2), abs=0.034)
    film.edit({"op": "move", "clip": "T", "at": 6})
    assert "start" not in film.clip("T").ties


def test_an_edit_that_leaves_its_word_is_reported_not_undone(film):
    r = film.edit({"op": "trim", "clip": "A", "duration": 0.6})
    assert film.at()["A"] == (0, 0.6) and film.at()["B"][0] == 0.6
    assert any("follow_words" in w for w in r["warnings"]) and "followed_their_words" not in r, r["followed_their_words"]
    film.edit({"op": "follow_words"})
    assert film.at()["B"][0] == fr(film.word("@pe"))


def test_trimming_the_main_track_to_a_word_leaves_the_voice(film):
    before = film.at()
    film.edit({"op": "trim", "clip": "A", "end": "@plyro"})
    got = film.at()
    assert got["A"][1] == got["B"][0] == fr(film.word("@plyro")) and got["line 1"] == before["line 1"] and got["line 2"] == before["line 2"] and got["C"] == before["C"]
    film.edit({"op": "trim", "clip": "C", "start": "@testăm#2"})
    assert film.at()["C"][0] == film.at()["B"][1] == fr(film.word("@testăm#2")) and film.at()["C"][1] == before["C"][1]


def test_split_halves_and_copies(film):
    film.edit({"op": "split", "clip": "C", "at": "@caz"})
    cs = sorted((c for c in film.store.doc.seq().tracks[0].clips), key=lambda c: c.start)
    assert cs[2].ties["end"].at == cs[3].ties["start"].at == "@caz" and cs[3].ties["end"].at == "@teste.end+0.4" and cs[2].ties["start"].at == "@automat"
    film.edit({"op": "replace", "clip": "line 1", "asset": film.voice("one fast", ONE, pace=0.2, gap=0.05)})
    a, b = sorted((c for c in film.store.doc.seq().tracks[0].clips), key=lambda c: c.start)[2:]
    assert a.end == pytest.approx(b.start) and b.src_in == pytest.approx(a.src_in + a.duration, abs=0.002) and on_words(film) < 0.75
    r = film.edit({"op": "duplicate", "clip": "T", "at": 0.2})
    copy = film.store.doc.seq().find(r["results"]["new_clips"][0])[1]
    assert not copy.ties
    film.edit({"op": "add_sequence", "name": "Copy", "id": "copy", "copy_of": "main"})
    s = film.store.doc.seq("copy")
    assert {t.at for tr in s.tracks for c in tr.clips for t in c.ties.values()} == {t.at for tr in film.store.doc.seq().tracks for c in tr.clips for t in c.ties.values()}


def test_ties_are_saved_and_travel_with_a_template(film, run, engine):
    raw = json.loads(film.store.file.read_text())
    assert '"@39.000"' in json.dumps(raw, ensure_ascii=False)
    film.edit({"op": "save_template", "name": "tied words test", "keep": ["track:v1"]})
    p2 = run("project_create", name="from template", format="320x180").data["project"]
    run("edit", project=p2, ops=[{"op": "apply_template", "name": "tied words test", "sequence": "new"}])
    st = engine.store(p2)
    seq = st.doc.seq("new")
    words = spoken.heard(st.doc, seq)
    assert len(words) == len(ONE.split()) + len(TWO.split())
    line = next(c for t in seq.tracks for c in t.clips if c.name == "line 1")
    run("edit", project=p2, sequence="new", ops=[{"op": "move", "clip": line.id, "by": 0.0}, {"op": "speed", "clip": line.id, "speed": 1.25}])
    seq = st.doc.seq("new")
    words = spoken.heard(st.doc, seq)
    assert max(abs(q.pos - spoken.again(words, q.tie, 30, q.pos).t) for q in spoken.links(seq)) * 30 < 0.75


def test_a_corrected_transcript_keeps_the_ties(film, run):
    r = run("transcript_edit", project=film.project, asset=film.two, replace={"39.000": "39 de mii"}).data
    assert film.clip("T").ties["start"].at == "@39 de mii" and "warnings" not in r
    film.edit({"op": "move", "clip": "line 2", "by": 0.3})
    assert on_words(film) < 0.75


def test_a_transcript_with_other_times_moves_the_edits(film, engine):
    from framewright.ops.words import kept

    d = json.loads(json.dumps(tx.load(film.store.doc, film.two)))
    for w in d["words"]:
        w["t0"], w["t1"] = w["t0"] + 0.2, w["t1"] + 0.2
    with kept(film.store, "again") as out:
        tx.save(film.store.doc, film.two, d)
    assert out["followed"]["moved"] and on_words(film) < 0.75


def test_a_voice_line_that_waits_for_another(talk):
    talk.edit({"op": "move", "clip": "line 2", "at": "@plyro.end+0.15"})
    a = talk.at()
    talk.edit({"op": "replace", "clip": "line 1", "asset": talk.voice("one fast", ONE, pace=0.2, gap=0.05)})
    assert talk.at()["line 2"][0] == fr(talk.word("@plyro.end+0.15")) < a["line 2"][0]


def test_finished_edits_are_tied_afterwards(talk):
    a = talk.clip_asset
    talk.edit(
        {"op": "add", "asset": a, "track": "v1", "at": 0, "duration": 1.3, "name": "A"}, {"op": "add", "asset": a, "track": "v1", "at": 1.3, "duration": 2.1, "src_in": 3, "name": "B"},
        {"op": "add", "asset": a, "track": "v1", "at": 3.4, "duration": 2.4, "src_in": 5, "name": "C"}, {"op": "add", "text": "t", "at": 4.8, "duration": 0.8, "name": "T"}, {"op": "zoom", "clip": "C", "start": 0.6, "end": 1.9},
    )  # fmt: skip
    before = talk.at()
    r = talk.edit({"op": "tie_to_words"})["results"]
    assert talk.at() == before and r["tied"] == 3 and r["zooms"] == 2
    talk.edit({"op": "replace", "clip": "line 1", "asset": talk.voice("one fast", ONE, pace=0.2, gap=0.05)})
    d = before["line 2"][0] - talk.at()["line 2"][0]
    assert d > 0.3 and talk.at()["C"][0] == pytest.approx(before["C"][0] - d, abs=0.034) and talk.at()["T"][0] == pytest.approx(before["T"][0] - d, abs=0.034)
    assert talk.edit({"op": "untie_words"})["results"]["untied"] > 3 and not spoken.links(talk.store.doc.seq())


def test_one_narration_cut_in_pieces_is_replaced_piece_by_piece(talk):
    text = f"{ONE} {TWO}"
    whole, fast = talk.voice("whole", text), talk.voice("whole fast", text, pace=0.2, gap=0.05)
    talk.edit({"op": "remove", "clip": "track:Voice"}, {"op": "add", "asset": whole, "track": "Voice", "at": 0, "src_out": "@plyro.end", "name": "p1"}, {"op": "add", "asset": whole, "track": "Voice", "at": 4, "src_in": "@automat", "name": "p2"}, {"op": "add", "text": "t", "at": "@fiecare", "duration": 1, "name": "T"})
    talk.edit({"op": "replace", "clip": "track:Voice", "asset": fast})
    said = [w.text for w in spoken.heard(talk.store.doc, talk.store.doc.seq())]
    assert said == [*ONE.split(), *TWO.split()[1:]] and talk.at()["T"][0] == fr(talk.word("@fiecare"))


def test_a_picture_that_is_nested_hears_the_voice_outside(talk):
    talk.edit({"op": "add", "asset": talk.clip_asset, "track": "v1", "at": 0, "duration": 6, "name": "rec"})
    r = talk.edit({"op": "nest", "clip": "rec", "name": "Window"})["results"]
    seq = talk.store.doc.seq(r["sequence"])
    assert spoken.seq_time(talk.store.doc, seq, "@plyro") == pytest.approx(talk.word("@plyro"), abs=0.01)
    talk.edit({"op": "move", "clip": r["clip"], "at": 0.5})
    assert spoken.seq_time(talk.store.doc, seq, "@plyro") == pytest.approx(talk.word("@plyro") - 0.5, abs=0.01)


def test_an_edit_can_be_looked_at_first(film):
    before = film.at()
    r = film.edit({"op": "move", "clip": "line 2", "by": 0.5}, dry_run=True)
    assert r["followed_their_words"]["moved"] and film.at() == before


def test_words_in_effects_captions_and_cameras(talk):
    talk.edit({"op": "add", "asset": talk.clip_asset, "track": "v1", "at": 0, "duration": 6, "name": "rec"}, {"op": "captions", "style": "clean", "breaks": ["@fiecare"]})
    talk.edit({"op": "add_effect", "clip": "rec", "effect": {"type": "glow", "start": "@pe", "end": "@plyro.end"}}, {"op": "hide_captions", "start": "@peste", "end": "@teste.end"}, {"op": "camera", "zoom": {"kf": [["@pe", 1], ["@plyro", 1.2]]}})
    where = lambda: (talk.clip("rec").effects[0].start, talk.clip("Captions").captions.hide[0][0], talk.clip("Captions").captions.breaks[0], talk.store.doc.seq().camera.zoom["kf"][1]["t"])  # noqa: E731
    say = lambda: [talk.word(w) for w in ("@pe", "@peste", "@fiecare", "@plyro")]  # noqa: E731
    assert where() == pytest.approx(say(), abs=0.02)
    talk.edit({"op": "replace", "clip": "line 1", "asset": talk.voice("one fast", ONE, pace=0.2, gap=0.05)}, {"op": "move", "clip": "line 2", "by": 0.3})
    assert where() == pytest.approx(say(), abs=0.02)
