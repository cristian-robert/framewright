"""The check of a generated voice against its text, on what recognisers really wrote down."""

from __future__ import annotations

import pytest

from framewright.ai import _speech_check as chk
from framewright.ai._speech_spoken import speakable


def heard(text: str, conf: float = 0.95, weak: dict[str, float] | None = None) -> list[dict]:
    out, t = [], 0.1
    for w in text.split():
        d = 0.06 * len(w)
        out.append({"t0": t, "t1": t + d, "text": w, "conf": (weak or {}).get(w, conf)})
        t += d + 0.02
    return out


def judged(text: str, a: str, b: str, lang: str = "ro", custom: dict | None = None, weak_a: dict | None = None, weak_b: dict | None = None) -> chk.Verdict:
    return chk.judge(speakable(text, lang, custom), {"parakeet": heard(a, weak=weak_a), "whisper-large": heard(b, weak=weak_b)}, lang)


@pytest.mark.parametrize(("text", "a", "b"), [
    ("Dar cine a testat-o?", "Dar cine a testat o?", "Dar cine a testat-o"),
    ("Peste 39.000 de teste și 23.225 pentru site.", "Peste 39.000 de teste și 23.225 pentru site.", "Peste 30 9 mii de teste și 23.220 5 pentru site."),
    ("Costă 1.299,99 lei.", "Costă 1299 de lei și 99 de bani.", "Costă 1.299 lei și 99 de bani."),
    ("Trimite un e-mail.", "Trimite un email.", "Trimite un e-mail."),
    ("La ora 18:30.", "La ora 18 și 30.", "La ora 18:30."),
    ("Nicio problemă.", "Nici o problemă.", "Nicio problemă."),
])  # fmt: skip
def test_the_same_words_written_differently_are_right(text, a, b):
    v = judged(text, a, b)
    assert v.ok, [w for w in v.words if not w["ok"]]
    assert v.score > 0.9


@pytest.mark.parametrize(("text", "a", "b", "wrong"), [
    ("Dar cine a testat-o?", "Darcina testat o.", "Dar Sina a testat-o?", "cine"),
    ("Dar cine a testat-o?", "Dar cine a testat", "Dar cine atesta", "testat-o?"),
    ("Peste 23.225 pentru site.", "Peste 23.125 pentru site.", "Peste 23.125 pentru site.", "23.225"),
    ("Intră pe bluefoxship.com.", "Intră pe bluefogship.com.", "Intră pe blue fog ship.com.", "bluefoxship.com."),
])  # fmt: skip
def test_wrong_words_are_named(text, a, b, wrong):
    v = judged(text, a, b)
    assert not v.ok
    bad = [w["text"] for w in v.words if not w["ok"]]
    assert wrong in bad and v.words[[w["text"] for w in v.words].index(wrong)]["heard"]


def test_a_guess_is_not_proof():
    text = "Aplicația a testat-o cineva."
    good = judged(text, text, text)
    assert good.ok
    # the clean spelling comes from one recogniser that is unsure, the literal one heard something else
    v = judged(text, "Aplicația a testado cineva.", text, weak_b={"testat-o": 0.55})
    assert [w["text"] for w in v.words if not w["ok"]] == ["testat-o"]
    # both write the right word and neither is sure
    v = judged(text, text, text, weak_a={"testat-o": 0.4}, weak_b={"testat-o": 0.45})
    assert not v.ok and v.score < good.score


def test_words_on_top_and_silence():
    v = judged("Sună acum.", "Sună acum acum măi.", "Sună acum acum măi.")
    assert v.extra and not v.ok
    v = judged("Sună acum.", "", "")
    assert not v.ok and all(w["heard"] == ["(nothing)"] for w in v.words)


def test_the_own_list_decides_what_is_right():
    v = judged("Noi testăm plyro.", "Noi testăm Pliro.", "Noi testăm pliro.", custom={"plyro": "pliro"})
    assert v.ok and v.words[-1]["text"] == "plyro."


def test_times_follow_the_written_words():
    said = speakable("Costă 39.000 lei azi.", "ro")
    ws = [{"t0": 0.0, "t1": 0.4, "text": "Costă", "conf": 1.0}, {"t0": 0.5, "t1": 1.7, "text": "39.000", "conf": 1.0}, {"t0": 1.8, "t1": 1.95, "text": "de", "conf": 1.0}, {"t0": 2.0, "t1": 2.3, "text": "lei", "conf": 1.0}, {"t0": 2.4, "t1": 2.8, "text": "azi.", "conf": 1.0}]
    v = chk.judge(said, {"parakeet": ws}, "ro")
    assert v.times[1] == pytest.approx((0.5, 1.7)) and v.times[2] == pytest.approx((1.8, 2.3)) and v.times[3] == pytest.approx((2.4, 2.8))


def test_letters_are_paired_cheaply():
    p = chk.pair_letters("testato", "tesato")
    assert sum(a is not None and b is not None for a, b in p) == 6 and (3, None) in p
    assert chk.pair_letters("", "ab") == [(None, 0), (None, 1)]
