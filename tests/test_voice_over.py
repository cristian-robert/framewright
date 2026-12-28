"""Voice-over with a stand-in ElevenLabs: exact times, a price that is agreed to, nothing paid twice, and what goes wrong."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

from framewright.ai import _speech_check as chk
from framewright.ai import _speech_eleven as el
from framewright.ai import _speech_models as models
from framewright.ai import _speech_voice as vo
from framewright.ai import registry as reg
from framewright.core import keys
from framewright.core.errors import UserError
from standin_eleven import KEY, LEAD, STEP

IOANA = "roIoana0000000000001"
LONG = " ".join(f"Propoziția cu numele {chr(97 + i % 26)}{chr(97 + i // 26)} este aici." for i in range(40))  # about 1400 characters, two parts


def tts(tmp_path, **p):
    t = reg.get("tts")
    return t.fn(reg.Job(out=tmp_path), None, reg.check_params(t, {"language": "ro", "voice": "Ioana", **p}))


# ---- what is said, and when


def test_captions_keep_the_written_form_with_exact_times(tmp_path, eleven):
    r = tts(tmp_path, text="Costă 1.299 lei azi.")
    told = "Costă o mie două sute nouăzeci și nouă de lei azi."
    assert [q["text"] for q in eleven.spoken] == [told] and eleven.spoken[0]["model_id"] == "eleven_v4" and eleven.spoken[0]["language_code"] == "ro"
    ws = r.transcript["words"]
    assert [w["text"] for w in ws] == ["Costă", "1.299", "lei", "azi."] and r.data["word_times"] == "from ElevenLabs"
    zero = LEAD - 0.03  # the silence before the voice is cut off, except 0.03 s
    for w, start, end in zip(ws, (0, 6, told.index("de lei"), told.index("azi")), (5, told.index(" de lei"), told.index(" azi"), len(told) - 1)):
        assert w["t0"] == pytest.approx(LEAD + start * STEP - zero, abs=0.03) and w["t1"] == pytest.approx(LEAD + end * STEP - zero, abs=0.03), w
    assert r.data["read_as"] == {"1.299": "o mie două sute nouăzeci și nouă", "lei": "de lei"}
    c = r.data["characters"]
    assert c["used"] == len(told) and c["left"] == 29000 - len(told) and c["account"] == "main" and c["plan"] == "creator"


def test_the_times_fit_the_sound(tmp_path, eleven):
    import soundfile as sf

    r = tts(tmp_path, text="Prima parte aici.\n\nA doua parte, puțin mai lungă, urmează.", speed=1.2)
    y, sr = sf.read(r.assets[0].path)
    loud = lambda a, b: float(np.abs(y[int(a * sr) : int(b * sr)]).max())
    ws = r.transcript["words"]
    assert len(eleven.spoken) == 2 and eleven.spoken[0]["next_text"].startswith("A doua") and eleven.spoken[1]["previous_text"] == "Prima parte aici."
    for w in ws:
        mid = (w["t0"] + w["t1"]) / 2
        assert loud(mid - 0.02, mid + 0.02) > 0.05, w
    assert loud(ws[2]["t1"] + 0.1, ws[3]["t0"] - 0.1) < 0.01  # the pause between the parts
    slow = tts(tmp_path, text="Prima parte aici.\n\nA doua parte, puțin mai lungă, urmează.")
    assert slow.data["seconds"] == pytest.approx(r.data["seconds"] * 1.2, rel=0.03) and slow.data["characters"]["used"] == 0


def test_english_numbers_are_left_to_the_voice(tmp_path, eleven):
    tts(tmp_path, text="Only $1,299.99, SMS us!", language="en", voice="Brian", pronounce={"sms": "ess em ess"})
    assert eleven.spoken[0]["text"] == "Only $1,299.99, ess em ess us!"


def test_directions_and_ipa(tmp_path, eleven):
    r = tts(tmp_path, text="[excited] Noi suntem plyro! [whispers] Hai.", pronounce={"plyro": "/ˈpliro/"})
    assert eleven.spoken[0]["text"] == "[excited] Noi suntem /ˈpliro/! [whispers] Hai."
    assert [w["text"] for w in r.transcript["words"]] == ["Noi", "suntem", "plyro!", "Hai."]
    tts(tmp_path, text="[excited] Noi suntem plyro!", pronounce={"plyro": "/ˈpliro/"}, model="eleven_multilingual_v2")
    assert eleven.spoken[1]["text"] == "Noi suntem pliro!" and "language_code" not in eleven.spoken[1]


def test_times_survive_small_changes_and_a_missing_alignment():
    p = vo.part(["Costă 5 lei, zău."], "ro", {}, "eleven_v4")
    al = {"characters": list("Costă  cinci lei , zău."), "character_start_times_seconds": [i * 0.1 for i in range(23)], "character_end_times_seconds": [i * 0.1 + 0.1 for i in range(23)]}
    ts = vo.word_times(p, al)
    assert [t and round(t[0], 1) for t in ts] == [0.0, 0.7, 1.3, 1.9]
    assert vo.word_times(p, None) == [None] * 4


# ---- what it costs


def test_the_same_text_is_paid_for_once(tmp_path, eleven):
    a = tts(tmp_path, text="Un anunț.\n\nAl doilea.")
    assert a.data["characters"]["used"] == 19 and eleven.paid == 2
    b = tts(tmp_path, text="Un anunț.\n\nAl doilea.", speed=1.1, spend=99999, account="main")
    assert eleven.paid == 2 and b.data["characters"] == {**b.data["characters"], "used": 0, "paid_before": 19}
    c = tts(tmp_path, text="Un anunț.\n\nAl treilea.")  # only the part that changed
    assert eleven.paid == 3 and c.data["characters"]["used"] == 11 and [x.get("paid_before") for x in c.data["parts"]] == [True, None]
    tts(tmp_path, text="Un anunț.\n\nAl treilea.", take={"2": 2})
    assert eleven.paid == 4 and eleven.spoken[-1]["text"] == "Al treilea." and eleven.spoken[-1]["seed"] == 2
    tts(tmp_path, text="Un anunț.\n\nAl treilea.", stability=0.4)
    assert eleven.paid == 6 and eleven.spoken[-1]["voice_settings"] == {"stability": 0.4, "similarity_boost": 0.75}
    with pytest.raises(UserError, match="There is no part 3"):
        tts(tmp_path, text="Un anunț.\n\nAl treilea.", take={"3": 2})


def test_a_long_text_needs_the_number_it_was_told(tmp_path, eleven):
    plan = tts(tmp_path, text=LONG, plan_only=True)
    need = plan.data["characters"]["would_use"]
    assert need > 1000 and plan.assets == [] and f"spend={need}" in plan.use and plan.data["about_seconds"] > 60
    with pytest.raises(UserError) as e:
        tts(tmp_path, text=LONG)
    assert f"{need:,} characters" in e.value.message and "29,000 left" in e.value.message and "Nothing was generated" in e.value.message and e.value.hint.endswith(f"spend={need}")
    for wrong in (need - 1, need + 1, 5000):
        with pytest.raises(UserError, match="Nothing was generated"):
            tts(tmp_path, text=LONG, spend=wrong)
    assert eleven.paid == 0
    r = tts(tmp_path, text=LONG, spend=str(need))
    assert r.data["characters"]["used"] == need and len(eleven.spoken) == 2
    # a cheaper model charges less for as many characters, and asks all the same
    with pytest.raises(UserError, match=f"costs {(need + 1) // 2:,}|costs {need // 2 + 1:,}"):
        tts(tmp_path, text=LONG, model="eleven_v4_turbo")
    with pytest.raises(UserError, match="spend must be"):
        tts(tmp_path, text=LONG, spend="yes")


def test_a_short_text_with_a_lower_limit_is_refused(tmp_path, eleven):
    with pytest.raises(UserError, match="Nothing was generated"):
        tts(tmp_path, text="Un anunț.", spend=3)
    assert eleven.paid == 0


def test_more_than_is_left_needs_consent_whatever_the_size(tmp_path, eleven):
    eleven.used = 29995
    with pytest.raises(UserError, match="not enough unless credits were bought"):
        tts(tmp_path, text="Un anunț.")
    eleven.extra = "unlimited"
    with pytest.raises(UserError, match="billed on top of the plan"):
        tts(tmp_path, text="Un anunț.")
    assert eleven.paid == 0
    assert tts(tmp_path, text="Un anunț.", spend=9).data["characters"]["used"] == 9


def test_a_voice_with_its_own_price(tmp_path, eleven):
    r = tts(tmp_path, text="Hello there.", language="en", voice="Expensive Bill")
    assert r.data["characters"]["used"] == 24
    assert tts(tmp_path, text="Hello there.", language="en", voice="Brian", model="eleven_v4_turbo").data["characters"]["used"] == 6
    # a price nobody announced is learned from the first bill
    eleven.voices[4]["sharing"] = {"rate": 3.0}
    assert tts(tmp_path, text="Hello again.", language="en", voice="Brian").data["characters"]["used"] == 36
    assert tts(tmp_path, text="And once more.", language="en", voice="Brian", plan_only=True).data["characters"]["would_use"] == 42


def test_a_failure_halfway_keeps_what_was_paid(tmp_path, eleven):
    text = "Partea unu.\n\nPartea doi.\n\nPartea trei."
    eleven.refuse = {1: (500, {"code": "internal_error", "message": "oops"}, {})}
    with pytest.raises(UserError) as e:
        tts(tmp_path, text=text)
    assert "Part 2 of 3" in e.value.message and "1 of 3 parts were made before this and are kept" in e.value.hint and "costs 23 characters" in e.value.hint
    assert eleven.paid == 2  # no second try of its own
    r = tts(tmp_path, text=text)
    assert r.data["characters"]["used"] == 23 and [q["text"] for q in eleven.spoken] == ["Partea unu.", "Partea doi.", "Partea trei."]


def test_a_voice_dearer_than_it_said_stops_after_the_first_part(tmp_path, eleven):
    need = tts(tmp_path, text=LONG, plan_only=True).data["characters"]["would_use"]
    next(v for v in eleven.voices if v["voice_id"] == IOANA)["sharing"] = {"rate": 3.0}  # nobody announced it
    with pytest.raises(UserError, match="costs more than it said") as e:
        tts(tmp_path, text=LONG, spend=need)
    assert eleven.paid == 1 and "spend=" in e.value.hint
    rest = int(e.value.hint.split("spend=")[1].split(",")[0])
    assert tts(tmp_path, text=LONG, spend=rest).data["characters"]["used"] == rest and len(eleven.spoken) == 2


def test_cancelling_keeps_what_was_paid(tmp_path, eleven):
    t = reg.get("tts")
    job = reg.Job(out=tmp_path, is_cancelled=lambda: eleven.paid >= 1)
    with pytest.raises(reg.Cancelled):
        t.fn(job, None, reg.check_params(t, {"text": "Partea unu.\n\nPartea doi.", "language": "ro", "voice": "Ioana"}))
    assert eleven.paid == 1 and tts(tmp_path, text="Partea unu.").data["characters"]["used"] == 0


# ---- what can go wrong


@pytest.mark.parametrize(("refusal", "says", "hint"), [
    ((401, {"code": "invalid_api_key", "message": "bad key"}, {}), "does not accept the key of the ElevenLabs account 'main'", "framewright key add elevenlabs --account main"),
    ((402, {"code": "insufficient_credits", "message": "not enough"}, {}), "not enough characters left", "account='client'"),
    ((401, {"status": "quota_exceeded", "message": "This request exceeds your quota"}, {}), "not enough characters left", "filled up again"),
    ((402, {"code": "paid_plan_required", "message": "Free users cannot use library voices"}, {}), "plan of the ElevenLabs account 'main' does not include this voice", "Choose another"),
    ((403, {"code": "voice_access_denied", "message": "no access"}, {}), "does not include this voice", "Choose another"),
    ((403, {"code": "insufficient_permissions", "message": "text_to_speech"}, {}), "may not do this", "permissions Text to Speech"),
    ((422, [{"loc": ["body", "text"], "msg": "too odd", "type": "x"}], {}), "body.text: too odd", None),
    ((503, "Service unavailable", {}), "problem on its side (503)", "not certain"),
    ((0, None, {}), "connection broke while ElevenLabs was speaking", "may have been charged"),
])  # fmt: skip
def test_refusals_say_what_to_do(tmp_path, eleven, refusal, says, hint):
    keys.add("elevenlabs", "client", KEY)
    eleven.refuse = {0: refusal}
    with pytest.raises(UserError) as e:
        tts(tmp_path, text="Un anunț.")
    assert says in e.value.message and (hint or "") in str(e.value.hint)
    assert eleven.paid == 1 and KEY not in str(e.value)


def test_a_rate_limit_is_waited_out_because_it_costs_nothing(tmp_path, eleven):
    busy = (429, {"code": "concurrent_limit_exceeded", "message": "Too many"}, {"Retry-After": "0.01"})
    eleven.refuse = {0: busy, 1: busy}
    assert tts(tmp_path, text="Un anunț.").data["characters"]["used"] == 9 and len(eleven.spoken) == 1
    eleven.count, eleven.refuse = 0, dict.fromkeys(range(9), busy)
    with pytest.raises(UserError, match="turning requests away"):
        tts(tmp_path, text="Altceva.")
    assert eleven.count == 4


def test_no_internet(tmp_path, eleven, monkeypatch):
    tts(tmp_path, text="Un anunț.")
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "http://127.0.0.1:9")
    r = tts(tmp_path, text="Un anunț.")  # paid for, so it needs nobody
    assert r.data["characters"]["left"] is None and "No connection" in r.data["characters"]["note"]
    with pytest.raises(UserError, match="No connection to ElevenLabs"):
        tts(tmp_path, text="Altceva.")


def test_a_free_plan_is_not_for_ads(tmp_path, eleven):
    eleven.tier = "free"
    r = tts(tmp_path, text="Un anunț.")
    assert "commercially" in r.data["characters"]["note"] and eleven.spoken[0]["format"] == "mp3_44100_128"


# ---- voices


def test_choosing_a_voice(tmp_path, eleven):
    a = el.account()
    assert a.find("ioana")["id"] == IOANA == a.find(IOANA)["id"] == a.find("Ioana - Warm Narrator")["id"]
    with pytest.raises(UserError, match="No voice 'Maria'"):
        a.find("Maria")
    assert a.find("Zz" * 10)["category"] == "library"  # a voice of the public library, by its id
    eleven.voices.append({**eleven.voices[1], "voice_id": "roAndrei000000000099"})
    a.forget()
    with pytest.raises(UserError, match="2 voices are called 'Andrei'"):
        a.find("Andrei")
    with pytest.raises(UserError) as e:
        tts(tmp_path, text="Un anunț.", voice=None)
    assert "No voice is chosen for ro" in e.value.message and e.value.hint.index("Ioana") < e.value.hint.index("Brian") < e.value.hint.index("Sarah")
    assert eleven.paid == 0


def test_a_voice_added_a_moment_ago_is_found(eleven, monkeypatch):
    a = el.account()
    a.voices()
    eleven.voices.append({**eleven.voices[0], "voice_id": "roNew000000000000007", "name": "Dana"})
    later = el.time.time() + 60
    monkeypatch.setattr(el.time, "time", lambda: later)
    assert a.find("Dana")["id"] == "roNew000000000000007"


def test_the_catalogue_lists_the_voices_of_the_account(run, eleven, keychain):
    d = run("catalog", kind="voices").data
    assert d["total"] == 5
    text = str(d)
    assert "Ioana - Warm Narrator" in text and "2 times the characters" in text and "takes this default voice away on 2026-12-31" in text
    asked = len(eleven.asked)
    run("catalog", kind="voices", query="ioana")
    assert len(eleven.asked) == asked  # from the stored list
    keys.remove("elevenlabs", "main")
    with pytest.raises(UserError, match="no ElevenLabs key yet"):
        run("catalog", kind="voices")
    assert "no ElevenLabs key" in run("catalog").data["kinds"]["voices"]
    assert run("catalog", kind="all", id="hormozi").data


def test_the_project_keeps_a_voice_per_language(run, engine, eleven):
    p = run("project_create", name="own voice").data["project"]
    run("project_history", project=p, action="brand", value={"voices": {"ro": "Ioana", "en": "Brian"}, "pronounce": {"plyro": "pliro"}})
    d = run("media_tool", project=p, tool="tts", params={"text": "Noi suntem plyro.", "language": "ro"}).data
    assert d["voice"]["id"] == IOANA and eleven.spoken[0]["text"] == "Noi suntem pliro." and d["segments"][0]["text"] == "Noi suntem plyro."
    run("media_tool", project=p, tool="tts", params={"text": "We are here.", "language": "en"})
    assert eleven.spoken[1]["voice"] == "enBrian0000000000005"
    run("media_tool", project=p, tool="tts", params={"text": "We are here.", "language": "en", "voice": "Andrei"})
    assert eleven.spoken[2]["voice"] == "roAndrei000000000002"
    # said again: the same file, no new asset, nothing paid
    again = run("media_tool", project=p, tool="tts", params={"text": "Noi suntem plyro.", "language": "ro"}).data
    assert again["new_assets"][0]["asset"] == d["new_assets"][0]["asset"] and again["characters"]["used"] == 0 and eleven.paid == 3
    assert run("project_history", project=p, action="brand", value={"voices": {"en": None}}).data["brand"]["voices"] == {"ro": "Ioana"}
    with pytest.raises(UserError, match="one voice per language"):
        run("project_history", project=p, action="brand", value={"voices": "Ioana"})


def test_a_key_given_with_the_call_reaches_the_job(run, engine, eleven):
    from framewright.capture import secrets
    from framewright.server.daemon import invoke

    keys.remove("elevenlabs", "main")
    p = run("project_create", name="shell key").data["project"]
    secrets.GIVEN.set({"ELEVENLABS_API_KEY": KEY})
    try:
        ok, content = invoke(engine, "media_tool", {"project": p, "tool": "tts", "params": {"text": "Un anunț.", "language": "ro", "voice": "Ioana"}})
    finally:
        secrets.GIVEN.set(None)
    assert ok and '"account": "environment"' in content[0]["text"] and KEY not in content[0]["text"]


# ---- the check


def test_the_check_names_doubtful_words_and_pays_for_nothing(tmp_path, eleven, monkeypatch):
    said = ["Vezi dasbordul nou.", "Apoi intră pe site."]
    calls: list[str] = []

    def listen(x, lang, ear):
        n = len(calls) % len(said)
        calls.append(ear)
        return [{"t0": i * 0.2, "t1": i * 0.2 + 0.18, "text": w, "conf": 0.95} for i, w in enumerate(said[n].split())]

    monkeypatch.setattr(vo, "_load_ears", lambda lang, progress: ["parakeet", "whisper-large"])
    monkeypatch.setattr(chk, "listen", listen)
    models.warm("whisper-large", lambda: "ears")
    r = tts(tmp_path, text="Vezi dashboard nou. Apoi intră pe site.")
    c = r.data["check"]
    assert c["checked_by"] == ["parakeet", "whisper-large"] and not c["all_words_understood"] and eleven.paid == 1
    d = c["doubtful"][0]
    assert d["word"] == "dashboard" and d["heard"] == ["dasbordul"] and d["try"] == {"dashboard": "deșbord"} and d["t"] == pytest.approx(5 * STEP, abs=0.05)
    assert "costs characters" in c["next"] and calls == ["parakeet"] * 2 + ["whisper-large"] * 2
    assert next(w for w in r.transcript["words"] if w["text"] == "dashboard")["conf"] < 1
    assert not models._warm  # the recognisers are out of memory again
    tts(tmp_path, text="Vezi dashboard nou. Apoi intră pe site.", speed=1.1)
    assert len(calls) == 4  # what was heard once is remembered
    assert "check" not in tts(tmp_path, text="Vezi dashboard nou. Apoi intră pe site.", check=False).data


# ---- the key


def test_the_key_is_in_no_file_log_or_reply(run, engine, eleven, keychain, capfd):
    import json

    from framewright.core.paths import home
    from framewright.server.daemon import invoke

    p = run("project_create", name="secret keeping").data["project"]
    out = []
    for args in ({"text": "Un anunț."}, {"text": "Alt anunț."}, {"text": LONG}, {"text": "Încă unul."}):
        eleven.refuse = {1: (401, {"code": "invalid_api_key", "message": f"The key {KEY} is wrong"}, {}), 2: (0, None, {})}
        out.append(invoke(engine, "media_tool", {"project": p, "tool": "tts", "params": {**args, "language": "ro", "voice": "Ioana"}}))
    assert [ok for ok, _ in out] == [True, False, False, False]
    assert "The key [hidden] is wrong" not in str(out)  # its own words are not even needed there
    seen = capfd.readouterr()
    everything = str(out) + seen.out + seen.err + json.dumps([j.public() for j in engine.jobs.values()], default=str)
    assert KEY not in everything and "0123456789abcdef" not in everything
    files = subprocess.run(["grep", "-rlF", "0123456789abcdef", str(home())], capture_output=True, text=True, check=False).stdout
    assert files == ""
    assert KEY in (keychain / "items.json").read_text()  # and yet it was there all the time


def test_nothing_local_speaks():
    from framewright.ai.models import MANIFEST

    reg.tools()
    assert not [m for m in MANIFEST if any(k in m for k in ("kokoro", "supertonic", "piper"))]
    assert "engine" not in reg.get("tts").params
    with pytest.raises(ImportError):
        __import__("framewright.ai._speech_tts")
