"""Speech tools: transcripts, speakers, translation, fillers and retakes, speech synthesis."""

from __future__ import annotations

from typing import Any

from ..core.errors import UserError
from ..core.model import Asset
from .registry import Job, NewAsset, P, Result, tool


def names(v: Any) -> list[str]:
    if not v:
        return []
    return [s.strip() for s in (v if isinstance(v, list) else str(v).replace("\n", ",").replace(";", ",").split(",")) if s.strip()]


def number(v: Any, name: str) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise UserError(f"{name}: expected a whole number, got {v!r}") from None


def need_words(job: Job, asset: Asset) -> dict[str, Any]:
    if not job.transcript or not job.transcript.get("words"):
        raise UserError(f"{asset.name} has no transcript", "Run the media tool 'transcribe' on it first.")
    return job.transcript


@tool("transcribe", "video,audio", "Speech to text with exact word times", {
    "language": P(None, desc="Two-letter code (en, ro, es...); empty = detect"),
    "model": P("auto", options=["auto", "turbo", "parakeet", "large"], desc="auto: most exact text for the language, keeps um/uh and repeated words. parakeet: fastest, 25 European languages. turbo: 99 languages, fast. large: slowest, for hard recordings"),
    "vocabulary": P(None, desc="Names and terms to spell right, comma separated. They only respell words that sound alike, never add any; takes about one more pass"),
    "prompt": P("", desc="Example of the wording or style to expect"),
}, returns="text, language, words with start/end/confidence, segments", models=("whisper-turbo", "whisper-large", "parakeet-v3", "silero-vad"), category="speech")  # fmt: skip
def transcribe(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_asr as asr

    tx = asr.transcribe(asset, p["model"], p["language"] or None, names(p["vocabulary"]), p["prompt"] or "", job.progress)
    weak = [{"t": w["t0"], "text": w["text"], "conf": w["conf"]} for w in tx["words"] if w["conf"] < 0.35]
    spoken = sum(w["t1"] - w["t0"] for w in tx["words"])
    data: dict[str, Any] = {"lang": tx["lang"], "model": tx["model"], "words": len(tx["words"]), "speech_seconds": round(spoken, 1), "text": tx["text"][:4000] + (" ..." if len(tx["text"]) > 4000 else "")}
    if weak:
        data["check"] = weak[:20]
    if not tx["words"]:
        data["note"] = "no speech found"
    return Result(data=data, transcript=tx, use="Captions with source='timeline' follow this transcript. Cut by words, or run find_fillers / find_retakes next.")


# ---- speakers


@tool("diarize", "video,audio", "Who speaks when; adds speaker names to the transcript", {
    "num_speakers": P(None, desc="Exact number of people when known; empty = find out"),
    "names": P(None, desc="Names in the order they first speak, comma separated"),
    "sensitivity": P(0.5, 0, 1, "Higher splits similar voices into more people (only when num_speakers is empty)"),
}, returns="turns, talk time per speaker, transcript with speakers", models=("pyannote-seg", "speaker-embed"), category="speech")  # fmt: skip
def diarize(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_asr as asr
    from . import _speech_speakers as spk

    count = number(p["num_speakers"], "num_speakers")
    if count is not None and not 1 <= count <= 20:
        raise UserError("num_speakers must be between 1 and 20")
    job.progress(0.02, "reading the sound")
    x = asr.mono16(asset)
    turns = spk.turns(x, count, float(p["sensitivity"]), lambda f, m: job.progress(0.05 + 0.85 * f, m))
    if not turns:
        return Result(data={"speakers": {}, "note": "no speech found"})
    given = names(p["names"])
    order: list[int] = []
    for t in turns:
        if t[2] not in order:
            order.append(t[2])
    label = {s: given[i] if i < len(given) else f"S{i + 1}" for i, s in enumerate(order)}
    named = [{"t0": round(a, 3), "t1": round(b, 3), "speaker": label[s]} for a, b, s in turns]
    talk = {n: round(sum(t["t1"] - t["t0"] for t in named if t["speaker"] == n), 2) for n in label.values()}
    tx = None
    data: dict[str, Any] = {"speakers": talk, "turns": named[:60], "turn_count": len(named)}
    if job.transcript and job.transcript.get("words"):
        words = spk.assign([dict(w) for w in job.transcript["words"]], named)
        mute = {n for n in talk if n not in {w["speaker"] for w in words}}
        if mute and count is None:
            data["voices_without_words"] = {n: talk.pop(n) for n in mute}  # laughter, breaths, people in the background
        tx = {**job.transcript, "words": words, "segments": asr.segments(words)}
        data["lines"] = [{"speaker": s.get("speaker"), "t0": round(s["t0"], 2), "text": s["text"][:90]} for s in tx["segments"][:12]]
    else:
        data["note"] = "No transcript yet: run transcribe, then diarize again to get speakers per word."
    return Result(data=data, sidecar={"turns": named, "speakers": talk}, transcript=tx, use="Captions can colour by speaker; for multicam, cut to the camera of whoever speaks. Rename with the 'names' parameter.")


# ---- translation


@tool("translate_transcript", "video,audio", "Translate the transcript, keeping its timing (offline)", {
    "to": P("en", desc="Target language: code or English name, e.g. ro, es, French"),
    "source": P(None, desc="Source language; empty = the transcript's"),
    "segments": P(None, desc="Your own translation, usually better than the offline model: a list of texts, or of {text}, one per transcript segment in order"),
}, returns="translated transcript with segment and word times", models=("translategemma-4b",), category="speech")  # fmt: skip
def translate_transcript(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    import json

    from . import _speech_asr as asr
    from . import _speech_translate as tr

    tx = need_words(job, asset)
    dst, src = tr.code(p["to"]), tr.code(p["source"] or tx.get("lang") or "en")
    segs = tx.get("segments") or asr.segments(tx["words"])
    own = p["segments"]
    if isinstance(own, str) and own.strip():
        try:
            own = json.loads(own)
        except json.JSONDecodeError:
            own = [s for s in own.split("\n") if s.strip()]
    if own:
        texts = [str(s.get("text", "")) if isinstance(s, dict) else str(s) for s in own]
        if len(texts) != len(segs):
            raise UserError(f"Got {len(texts)} translated segments for {len(segs)} in the transcript", "Send one text per segment, in order; use an empty text to skip one.")
        model = "agent"
    else:
        if src.split("-")[0] == dst.split("-")[0]:
            raise UserError(f"The transcript is already in {tr.LANGS[dst]}", "Set 'to' to another language.")
        texts = tr.translate(segs, src, dst, job.progress)
        model = "translategemma-4b"
    out = tr.rebuild(segs, texts, tx["words"], src, dst, model)
    fast = [{"t0": s["t0"], "text": s["text"][:60], "chars_per_second": round(len(s["text"]) / max(0.1, s["t1"] - s["t0"]))} for s in out["segments"] if len(s["text"]) / max(0.1, s["t1"] - s["t0"]) > 24]
    data: dict[str, Any] = {"lang": dst, "from": src, "model": model, "segments": len(out["segments"]), "text": out["text"][:4000]}
    if fast:
        data["hard_to_read_in_time"] = fast[:10]
    return Result(data=data, transcript=out, use=f"Stored beside the original. Show it with captions lang='{dst}'.")


# ---- clean-up


@tool("find_fillers", "video,audio", "Find um/uh, empty phrases, stutters, repeated words and long pauses", {
    "kinds": P("sounds,stutters,hedges,pauses", desc="Any of sounds (um, uh), stutters (repeated words), hedges (you know, like), pauses"),
    "long_pause": P(1.0, 0.2, 10, "Shortest pause to report", "s"),
    "keep_pause": P(0.25, 0, 2, "Silence left where a long pause is cut", "s"),
    "min_conf": P(0.5, 0, 1, "Hedges inside a sentence score low, so 0.5 leaves them alone"),
}, returns="ranges to cut, with text, kind and confidence", category="speech")  # fmt: skip
def find_fillers(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_text as txt

    tx = need_words(job, asset)
    kinds = set(names(p["kinds"]))
    known = {"sounds", "stutters", "hedges", "pauses"}
    if kinds - known:
        raise UserError(f"Unknown kinds: {', '.join(sorted(kinds - known))}", f"Choose from: {', '.join(sorted(known))}")
    words = tx["words"]
    total = max(asset.duration, words[-1]["t1"])
    hits = txt.fillers(words, tx.get("lang") or "en", kinds, float(p["long_pause"]), total, float(p["min_conf"]))
    keep = float(p["keep_pause"])
    cut: list[dict[str, Any]] = []
    for h in hits:
        i, j = h["words"]
        if h["kind"] == "pause":
            head, tail = i > 0, i < len(words)
            room = keep / 2 if head and tail else keep
            a, b = h["t0"] + (room if head else 0), h["t1"] - (room if tail else 0)
        else:
            # take the word and the gap after it; the gap before it stays as the natural breath
            before = words[i - 1]["t1"] if i else 0.0
            after = words[j]["t0"] if j < len(words) else total
            a = (before + h["t0"]) / 2 if h["t0"] - before < 0.06 else h["t0"] - 0.03
            b = min(after - min(0.04, (after - h["t1"]) / 2), h["t1"] + 0.5)
        if b - a > 0.03:
            cut.append({"t0": round(a, 3), "t1": round(b, 3), "kind": h["kind"], "text": h["text"], "conf": h["conf"]})
    count: dict[str, int] = {}
    for c in cut:
        count[c["kind"]] = count.get(c["kind"], 0) + 1
    merged = _union([(c["t0"], c["t1"]) for c in cut])
    saved = sum(b - a for a, b in merged)
    return Result(
        data={"count": count, "would_save_seconds": round(saved, 2), "ranges": cut[:100], "total": len(cut)},
        sidecar={"ranges": cut, "merged": [[round(a, 3), round(b, 3)] for a, b in merged]},
        use="Read the list, drop what should stay, then cut these source ranges from the clips (ripple). A 2-frame audio crossfade at each cut hides it.",
    )


def _union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 0.02:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


@tool("find_retakes", "video,audio", "Find lines that were said more than once and pick the take to keep", {
    "similarity": P(0.72, 0.4, 1, "Lower also groups takes with different wording"),
    "window": P(45.0, 5, 600, "Longest time between two takes of a line", "s"),
}, returns="groups of takes, which one to keep and why, ranges to cut", category="speech")  # fmt: skip
def find_retakes(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    from . import _speech_text as txt

    tx = need_words(job, asset)
    found = txt.retakes(tx["words"], float(p["window"]), float(p["similarity"]))
    cut = _union([(a, b) for g in found for a, b in g["cut"]])
    data: dict[str, Any] = {"groups": found[:40], "count": len(found), "cut": [[round(a, 3), round(b, 3)] for a, b in cut], "would_save_seconds": round(sum(b - a for a, b in cut), 2)}
    if not found:
        data["note"] = "No repeated takes found."
    return Result(data=data, sidecar={"groups": found, "cut": data["cut"]}, use="Read both wordings before cutting. 'cut' removes every take but the kept one, from the start of one take to the start of the next.")


# ---- voice-over with ElevenLabs


@tool("voices", "none", "List the voices of the ElevenLabs account", {
    "language": P(None, desc="Only voices at home in this language, e.g. ro, en"),
    "gender": P("any", options=["any", "female", "male"]),
    "account": P(None, desc="A stored account; empty = the default one"),
}, returns="names and ids for the tts tool and for dub", category="speech", cached=False)  # fmt: skip
def voices(job: Job, asset: Asset | None, p: dict[str, Any]) -> Result:
    from . import _speech_eleven as eleven

    vs = eleven.account(p["account"]).voices()
    if p["gender"] != "any":
        vs = [v for v in vs if v["gender"].lower() == p["gender"]]
    note = "Every voice speaks every language; one that is at home in the language sounds most natural."
    if p["language"]:
        home = [v for v in vs if eleven.speaks(v, p["language"])]
        note = note if home else f"No voice of this account is at home in {p['language']}: add one from the Voice Library in the ElevenLabs app. Until then these are all voices."
        vs = home or vs
    shown = []
    for v in eleven.ranked(vs, p["language"] or "en"):
        d = {"id": v["id"], "name": v["name"], **{k: v[k] for k in ("gender", "language", "desc", "category") if v[k]}}
        if v["rate"] != 1:
            d["costs"] = f"{v['rate']:g} times the characters"
        if "leaves" in v:
            d["desc"] = f"{d.get('desc', '')}; ElevenLabs takes this default voice away on {v['leaves']}".lstrip("; ")
        shown.append(d)
    return Result(data={"voices": shown[:200], "count": len(vs), "note": note}, sidecar={"voices": vs})


PRONOUNCE = 'How to say names and terms: {"plyro": "pliro", "ro": {"API": "a-pe-i"}}, IPA as "/ˈpliro/", or lines "plyro = pliro". Captions keep the written form. The project keeps such a list in its brand kit under "pronounce"; entries here win'


@tool("tts", "none", "Speak a text (voice-over) with an ElevenLabs voice, with exact word times for captions. Costs characters of the account", {
    "text": P("", desc="What to say, written normally: 1.299,99 lei, 24.12.2026, 18:30, 50%, site.ro, SMS are read out. A paragraph is said in one go; empty lines separate parts that are paid for separately. [excited], [whispers] direct the voice"),
    "voice": P(None, desc="Name or id from catalog(kind='voices'); empty = the project's voice for the language (brand kit, 'voices')"),
    "language": P(None, desc="Language of the text, e.g. en, ro; empty = detect"),
    "model": P("eleven_v4", options=["eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_multilingual_v2"], desc="eleven_v4 sounds best; eleven_v4_turbo costs half"),
    "speed": P(1.0, 0.8, 1.2, "1 = as spoken. Changing it is free"),
    "stability": P(None, 0, 1, "Low = livelier, high = even; empty = as set for the voice in the ElevenLabs app"),
    "pronounce": P(None, desc=PRONOUNCE),
    "take": P(1, desc='Another number is another performance of the same text, paid for again: 2, or {"3": 2} for the third part only'),
    "check": P(True, desc="Recognisers on this Mac listen and name words that may be wrong. Free"),
    "plan_only": P(False, desc="Only say what it would cost and how it will be read. Free"),
    "spend": P(None, desc="The number of characters the reply asked you to confirm (needed above 1000)"),
    "account": P(None, desc="A stored ElevenLabs account; empty = the default one"),
}, returns="audio file, its transcript with word times, the characters used and left, and words that may have come out wrong", models=("parakeet-v3", "whisper-turbo", "whisper-large"), category="speech", cached=False)  # fmt: skip
def tts(job: Job, asset: Asset | None, p: dict[str, Any]) -> Result:
    import hashlib
    import json

    import numpy as np

    from ..audio.source import SR, write_wav
    from ..core.paths import cache_dir
    from . import _speech_asr as asr
    from . import _speech_eleven as eleven
    from . import _speech_voice as vo
    from ._speech_spoken import book
    from ._speech_text import guess_language

    text = str(p["text"] or "").strip()
    if not text:
        raise UserError("tts needs a text")
    lang = (p["language"] or "").replace("_", "-") or guess_language(text)[0]
    speed = float(p["speed"])
    if not vo.SLOWEST <= speed <= vo.FASTEST:
        raise UserError(f"speed {speed:g} would not sound natural", f"{vo.SLOWEST} to {vo.FASTEST}; for more, use fewer or more words")
    who = eleven.account(p["account"])
    v = who.choose(p["voice"], lang)
    parts = vo.script(text, lang, book(p["pronounce"], lang), p["model"])
    if not parts:
        raise UserError("tts needs a text with words in it")
    settings = None if p["stability"] in (None, "") else {"stability": float(np.clip(float(p["stability"]), 0, 1)), "similarity_boost": 0.75}
    todo = vo.orders(parts, [v] * len(parts), lang, p["model"], settings, _takes(p["take"], len(parts)))
    b = eleven.bill(who, todo)
    changed = {w: s.say for q in parts for w, s in zip(q.words, q.said) if s.say != w and s.say in q.told}
    data: dict[str, Any] = {"voice": {"id": v["id"], "name": v["name"]}, "lang": lang, "model": p["model"], **({"read_as": dict(list(changed.items())[:40])} if changed else {})}
    if "leaves" in v:
        data["voice"]["note"] = f"ElevenLabs takes this default voice away on {v['leaves']}; choose another for new work"
    many = [{"part": i + 1, "characters": o.cost, **({"paid_before": True} if o.paid else {}), "text": " ".join(q.words)[:60]} for i, (o, q) in enumerate(zip(todo, parts))] if len(parts) > 1 else []
    if p["plan_only"]:
        seconds = sum(vo.rough_seconds(q, v["id"]) / speed + q.pause for q in parts)
        data |= {"about_seconds": round(seconds, 1), **({"parts": many} if many else {}), "characters": {**b.reply(), "used": 0, "would_use": b.need}}
        return Result(data=data, use="Nothing was generated. Call tts again without plan_only to have it spoken" + (f", with spend={b.need}." if b.big else "."))
    eleven.agree(b, eleven.number(p["spend"]))
    eleven.buy(who, b, todo, lambda f, m: job.progress(0.05 + 0.6 * f, m))
    takes = [vo.hear(o, q) for o, q in zip(todo, parts)]
    ears = vo.check(todo, parts, takes, lang, lambda f, m: job.progress(0.65 + 0.3 * f, m)) if p["check"] else []
    takes = [vo.paced(t, speed) for t in takes]
    out, starts = vo.assemble(takes, [q.pause / speed for q in parts])
    words = [{"t0": w["t0"] + at, "t1": w["t1"] + at, "text": w["text"], "conf": 1.0 if k["ok"] else k["score"]} for t, at in zip(takes, starts) for w, k in zip(t.words, t.verdict.words or [{"ok": True}] * len(t.words))]
    how = "estimated" if any(t.how == "estimated" for t in takes) else "from ElevenLabs"
    name = hashlib.sha1(json.dumps([[o.file.name for o in todo], [q.words for q in parts], speed], ensure_ascii=False).encode()).hexdigest()[:12]
    path = cache_dir("voice-over").resolve() / f"voice_{name}.wav"
    if not path.exists():
        write_wav(path, np.stack([out, out], 1))
    tx = asr.pack(words, lang.split("-")[0].lower(), f"elevenlabs:{v['name']}", word_times=how)
    data |= {"seconds": round(len(out) / SR, 2), "words": len(words), "word_times": how, "segments": [{"t0": s["t0"], "t1": s["t1"], "text": s["text"]} for s in tx["segments"][:40]], **({"parts": many} if many else {}), "characters": b.reply()}
    if p["check"]:
        data["check"] = vo.report(ears, [{**d, **({"part": i + 1} if many else {})} for i, (q, t, at) in enumerate(zip(parts, takes, starts)) for d in vo.doubts(q, t, at, lang)])
    return Result(
        data=data, assets=[NewAsset(str(path), " ".join(text.split()[:6])[:48], role="voice")], transcript=tx,
        use="Place the audio on a voice track. Captions with source='timeline' line up by themselves. Have a person listen once: a recogniser does not notice a wrong stress or accent.",
    )  # fmt: skip


def _takes(take: Any, parts: int) -> dict[int, int]:
    """Which performance of each part: one number for all, or {part: number}, parts counted from 1."""
    try:
        got = {int(k) - 1: int(n) for k, n in take.items()} if isinstance(take, dict) else dict.fromkeys(range(parts), int(take or 1))
    except (TypeError, ValueError):
        raise UserError("take must be a number, or {part: number}", 'Examples: 2, {"3": 2}') from None
    if bad := [k + 1 for k in got if not 0 <= k < parts]:
        raise UserError(f"There is no part {bad[0]}", f"The text has {parts}; empty lines separate them")
    if any(n < 1 for n in got.values()):
        raise UserError("Takes are counted from 1")
    return got
