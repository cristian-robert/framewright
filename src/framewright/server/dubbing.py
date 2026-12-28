"""Dub a sequence, a clip or a file into another language: transcript, translation, one fitted voice line per sentence, music and effects kept."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..ai import _speech_asr as asr
from ..ai import _speech_dub as db
from ..ai import _speech_eleven as eleven
from ..ai import _speech_speakers as spk
from ..ai import _speech_translate as tr
from ..ai import _speech_voice as vo
from ..ai._speech_spoken import book, join_books
from ..ai.registry import Cancelled
from ..audio.engine import AudioEngine
from ..audio.source import SR, write_wav
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Asset, CaptionSpec, Clip, Project, Sequence, Track
from ..core.paths import cache_dir
from ..core.store import ProjectStore, slugify
from ..core.timecode import snap
from ..core.timeline import overlaps
from ..media.probe import probe
from .engine import JobState

NOT_VOICE = ("music", "sfx", "ambience")
Tell = Callable[[float, str], None]


def _base(doc: Project, sequence: str | None, asset: str | None) -> tuple[Sequence, str, str]:
    """The timeline to dub (a file gets one of its own), and the id and name to build on."""
    if not asset:
        seq = doc.seq(sequence).model_copy(deep=True)
        return seq, seq.id, seq.name
    a = doc.asset(asset)
    if a.kind not in ("video", "audio") or not (a.has_audio or a.kind == "audio"):
        raise UserError(f"{a.name} has no sound to dub")
    now = doc.seq(sequence)
    w, h = (a.width // 2 * 2, a.height // 2 * 2) if a.kind == "video" else (now.width, now.height)
    fps = a.fps if a.kind == "video" and 1 <= a.fps <= 240 else now.fps
    clip = Clip(kind=a.kind, asset=a.id, duration=max(1 / fps, snap(a.duration, fps)), name=a.name)
    tracks = [Track(id="v1", name="Main"), Track(id="a1", type="audio", name="Original sound")]
    tracks[0 if a.kind == "video" else 1].clips.append(clip)
    stem = Path(a.name).stem or a.id
    return Sequence(id=slugify(stem), name=stem, width=w, height=h, fps=fps, tracks=tracks, loudness=now.loudness), slugify(stem), stem


def _talking(doc: Project, seq: Sequence, clip: str | None) -> list[tuple[Track, Clip]]:
    """Clips whose sound may be somebody speaking."""
    if clip and not seq.find(clip):
        named = [c.id for t in seq.tracks for c in t.clips if c.name == clip]
        if len(named) != 1:
            raise UserError(f"No clip {clip!r} in sequence {seq.id}", f"Clips: {', '.join(c.id for t in seq.tracks for c in t.clips)[:300]}")
        clip = named[0]
    solo = any(t.solo for t in seq.tracks)
    out = []
    for t in seq.tracks:
        if t.muted or (solo and not t.solo) or (t.bus in NOT_VOICE and not clip):
            continue
        for c in t.clips:
            if (clip and c.id != clip) or not c.enabled or c.audio.mute or c.kind not in ("video", "audio", "sequence"):
                continue
            if c.asset:
                a = doc.asset(c.asset)
                if not (a.has_audio or a.kind == "audio") or (set(a.tags) & {"sfx", "music", "stem", "music_compose"} and not clip):
                    continue
            out.append((t, c))
    return out


def _files(doc: Project, clips: list[tuple[Track, Clip]], depth: int = 0) -> list[str]:
    """Assets heard in these clips, nested sequences included."""
    ids: list[str] = []
    for _, c in clips:
        more = _files(doc, _talking(doc, doc.seq(c.sequence), None), depth + 1) if c.kind == "sequence" and depth < 6 else [c.asset] if c.asset else []
        ids += [x for x in more if x and x not in ids]
    return ids


def _only(seq: Sequence, ids: set[str]) -> Sequence:
    s = seq.model_copy(deep=True)
    for t in s.tracks:
        t.clips = [c for c in t.clips if c.id in ids]
    return s


def _key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def _part(tell: Tell, lo: float, hi: float) -> Tell:
    return lambda f, m: tell(lo + (hi - lo) * max(0.0, min(1.0, f)), m)


def _separate(folder: Path, doc: Project, c: Clip, x: np.ndarray, tell: Tell, cancelled: Callable[[], bool]) -> tuple[np.ndarray, str | None]:
    """(the voice of a clip as heard on the timeline, a file with everything else or None when nothing else is there)"""
    from ..ai.registry import Job, get
    from ..audio.source import as_float, load

    if c.asset and "tts" in doc.asset(c.asset).tags:
        return x, None  # made by a voice engine: nothing but voice
    key = _key("stems", hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest())
    rest = folder / f"background-{key}.wav"
    voice = folder / f"voice-{key}.wav"
    if not rest.exists() or not voice.exists():
        src = write_wav(folder / f"mix-{key}.wav", x, subtype="FLOAT")
        r = get("separate_stems").fn(Job(out=folder / f"stems-{key}", on_progress=tell, is_cancelled=cancelled), probe(src), {"stems": "vocals,music"})
        made = {Path(a.path).stem.rsplit("_", 1)[-1]: Path(a.path) for a in r.assets}
        made["music"].replace(rest)
        made["vocals"].replace(voice)
        Path(src).unlink(missing_ok=True)
        (folder / f"stems-{key}").rmdir()
    v, m = (as_float(np.asarray(load(probe(f)))) for f in (voice, rest))
    quiet = float(np.sqrt((m.astype(np.float64) ** 2).mean())) < 10 ** (-65 / 20)
    return v[: len(x)], None if quiet else str(rest)


def _dubbed(text: str, voice: dict[str, Any], p: vo.Part, t: vo.Take, speed: float, lang: str) -> db.Dub:
    """A finished line for the timeline."""
    y, _ = vo.assemble([t], [0.0])
    words = [{**w, "conf": 1.0 if k["ok"] else k["score"]} for w, k in zip(t.words, t.verdict.words or [{"ok": True}] * len(t.words))]
    return db.Dub(" ".join(p.words) or text, voice["name"], y, SR, words, speed=speed, doubt=vo.doubts(p, t, 0.0, lang))


def _translated(folder: Path, ss: list[db.Sentence], src: str, dst: str, tell: Tell) -> list[str]:
    f = folder / f"translation-{_key([(s.text, s.speaker) for s in ss], src, dst)}.json"
    if not f.exists():
        f.write_text(json.dumps(tr.translate([vars(s) for s in ss], src, dst, tell), ensure_ascii=False))
    return json.loads(f.read_text())


def _lines(lines: Any, ss: list[db.Sentence]) -> dict[int, str]:
    """The agent's own wording: a list with one text per sentence, or {number: text} for some of them."""
    if not lines:
        return {}
    if isinstance(lines, dict):
        try:
            got = {int(k): str(v) for k, v in lines.items()}
        except ValueError:
            raise UserError("lines: the keys are sentence numbers", 'Example: {"3": "shorter text"}') from None
        if bad := [k for k in got if not 0 <= k < len(ss)]:
            raise UserError(f"lines: there is no sentence {bad[0]}", f"They are numbered 0 to {len(ss) - 1}; plan_only=true lists them")
        return got
    texts = [str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in lines]
    if len(texts) != len(ss):
        raise UserError(f"Got {len(texts)} lines for {len(ss)} sentences", 'Send one text per sentence in order (plan_only=true lists them), or {"3": "text"} to change some')
    return dict(enumerate(texts))


def _level(x: np.ndarray) -> float | None:
    """Level of the voiced parts in dB."""
    m = np.abs(x).max(1) if x.ndim == 2 else np.abs(x)
    top = float(m.max(initial=0))
    if top < 1e-4:
        return None
    y = x[m > 0.05 * top]
    return float(10 * np.log10((y.astype(np.float64) ** 2).mean() + 1e-12))


def dub(
    eng: Any, st: ProjectStore, j: Any, to: str, sequence: str | None, asset: str | None, clip: str | None, lines: Any, voices: Any, speakers: int | None, source: str | None,
    captions: str | bool, name: str | None, replace: bool, plan_only: bool, pronounce: Any, spend: int | None, account: str | None,
) -> dict[str, Any]:
    stop = j.cancel.is_set

    def tell(f: float, m: str) -> None:
        if stop():
            raise Cancelled
        eng.update(j, min(0.99, f), m)

    dst = tr.code(to)
    two = dst.split("-")[0]
    doc = st.doc.model_copy(deep=True)
    base, sid, title = _base(doc, sequence, asset)
    if asset and clip:
        raise UserError("Give a clip or an asset, not both")
    folder = cache_dir("dub")
    who_pays = eleven.account(account)  # fails early without a key
    have = eleven.ranked(who_pays.voices(), dst)
    if not have:
        raise UserError(f"There is no voice in the ElevenLabs account {who_pays.name!r}", "Add one from the Voice Library in the ElevenLabs app")

    # ---- what is said
    clips = _talking(doc, base, clip)
    if not clips:
        raise UserError("Nothing here has sound that could be speech")
    files = _files(doc, clips)
    for n, a in enumerate(files):
        if not tx.path_for(doc, a).exists():
            tell(0.2 * n / len(files), f"transcribing {doc.asset(a).name}")
            sub = JobState(j.id, "tool", "transcribe")
            sub.cancel = j.cancel
            eng.run_tool(st, "transcribe", a, {"language": source}, sub)
    spoken_in = {a: (tx.load(doc, a) or {}).get("lang") or "" for a in files}
    langs = [spoken_in[a] for a in files if (tx.load(doc, a) or {}).get("words")]
    src = tr.code(source) if source else max(set(langs), key=langs.count) if langs else ""
    if not langs:
        raise UserError("Nobody speaks here", "If somebody does, transcribe the file with media_transcribe(model='large') and look at the text")
    if src.split("-")[0] == two:
        others = [x for x in langs if x.split("-")[0] != two]
        if not others:
            raise UserError(f"This is already spoken in {tr.LANGS[dst]}", "Set 'to' to another language, or 'source' when the transcript has the wrong one")
        src = others[0]
    # clips that already speak the new language keep their voice
    keep = [(t, c) for t, c in clips if any(spoken_in[a].split("-")[0] != two for a in _files(doc, [(t, c)]))]
    said = {c.id: tx.timeline_words(doc, _only(base, {c.id})) for _, c in keep}
    keep = [(t, c) for t, c in keep if said[c.id]]
    if not keep:
        raise UserError("No transcribed speech is heard here")
    words = [w.model_dump(exclude_none=True, exclude_defaults=True) for w in sorted((w for _, c in keep for w in said[c.id]), key=lambda w: w.t0)]

    # ---- voices apart from the rest
    end = base.end()
    mix = np.zeros((int(end * SR) + SR, 2), np.float32)
    rest: list[tuple[Track, Clip, float, str]] = []
    engine = AudioEngine(doc)
    for n, (t, c) in enumerate(keep):
        got = engine.clip_audio(base, t, c)
        if got is None:
            continue
        at, x = got
        v, other = _separate(folder, doc, c, x, _part(tell, 0.2 + 0.2 * n / len(keep), 0.2 + 0.2 * (n + 1) / len(keep)), stop)
        i = round(at * SR)
        lo, hi = max(0, i), min(len(mix), i + len(v))
        mix[lo:hi] += v[lo - i : hi - i]
        if other:
            rest.append((t, c, at, other))
    x16 = vo._resample(mix.mean(1), SR, asr.SR16)
    if speakers != 1 and not all(w.get("speaker") for w in words) and words[-1]["t1"] - words[0]["t0"] > 3:
        turns = spk.turns(x16, speakers, 0.5, _part(tell, 0.4, 0.45))
        named = [{"t0": a, "t1": b, "speaker": f"S{k + 1}"} for a, b, k in turns]
        if len({q["speaker"] for q in named}) > 1:
            words = spk.assign(words, named)
            order = list(dict.fromkeys(w["speaker"] for w in words))
            words = [{**w, "speaker": f"S{order.index(w['speaker']) + 1}"} for w in words]
    ss = db.sentences(words, end)
    who = list(dict.fromkeys(s.speaker for s in ss))
    heard = {k: np.concatenate([mix[int(s.t0 * SR) : int(s.t1 * SR)].mean(1) for s in ss if s.speaker == k]) for k in who}
    sort = {k: db.kind(v) for k, v in heard.items()}

    # ---- the new wording
    own = _lines(lines, ss)
    texts = [own.get(i, "") for i in range(len(ss))]
    if len(own) < len(ss):
        machine = _translated(folder, ss, src, dst, _part(tell, 0.45, 0.6))
        texts = [own.get(i, machine[i]) for i in range(len(ss))]
    custom = book(join_books(doc.brand.get("pronounce"), pronounce), dst)
    chosen: dict[str, dict[str, Any]] = {}
    if isinstance(voices, str):
        chosen = dict.fromkeys(who, who_pays.find(voices))
    elif isinstance(voices, dict):
        if bad := [k for k in voices if k not in who]:
            raise UserError(f"No speaker {bad[0]!r} here", f"Speakers: {', '.join(k or 'only one, give a voice as text' for k in who)}")
        chosen = {k: who_pays.find(str(v)) for k, v in voices.items()}
    kept = doc.brand.get("voices") or {}
    default = who_pays.choose(kept, dst) if any(str(k).split("-")[0].lower() == two and v for k, v in kept.items()) else have[0]
    every = {v["id"]: v for v in (*have, default, *chosen.values())}
    part_of = db.cast(db.settle(sort), have, default, {k: v["id"] for k, v in chosen.items()})
    voice = {i: every[part_of[s.speaker]] for i, s in enumerate(ss)}
    live = [i for i, t in enumerate(texts) if re.search(r"\w", vo.TAG.sub("", t))]
    model = "eleven_v4"
    parts = {i: vo.part([" ".join(texts[i].split())], dst, custom, model) for i in live}
    todo = {i: o for i, o in zip(live, vo.orders([parts[i] for i in live], [voice[i] for i in live], dst, model))}
    for n, i in enumerate(live):  # the melody goes on only within the words of one person
        if n and ss[live[n - 1]].speaker != ss[i].speaker:
            todo[i].before = ""
        if n + 1 < len(live) and ss[live[n + 1]].speaker != ss[i].speaker:
            todo[i].after = ""
    price = eleven.bill(who_pays, list(todo.values()))
    natural = {i: vo.hear(todo[i], parts[i]).seconds if todo[i].paid else vo.rough_seconds(parts[i], voice[i]["id"]) for i in live}
    unsure = [k or "the speaker" for k in who if k not in chosen and not sort[k][2]]
    ask = {"check_voices": f"It is not clear from the sound whether {', '.join(unsure)} is a man or a woman: look at who speaks and set voices, with an id from catalog(kind='voices')."} if unsure else {}
    if plan_only:
        return {
            "from": src, "to": dst, "speakers": {k or "one voice": {"voice": eleven.line(every[part_of[k]]), **_sounds(sort[k])} for k in who}, **ask,
            "lines": [{"n": i, "t0": round(s.t0, 2), "seconds": round(s.t1 - s.t0, 2), **({"speaker": s.speaker} if s.speaker else {}), "original": s.text, "text": texts[i], **_room(s, texts[i], natural.get(i))} for i, s in enumerate(ss)],
            "characters": {**price.reply(), "used": 0, "would_use": price.need},
            "next": "Nothing was generated. Improve the wording where needed and call dub again with lines=[one text per sentence] or lines={\"3\": \"new text\"}; other lines cost other characters. "
            "fits is an estimate until a line is spoken; false needs a text of at most max_characters." + (f" To have these lines spoken: spend={price.need}." if price.big else ""),
        }  # fmt: skip

    # ---- say it once, then hurry only what runs over: that is done here and costs nothing
    eleven.agree(price, spend)
    eleven.buy(who_pays, price, list(todo.values()), _part(tell, 0.62, 0.85))
    takes = {i: vo.hear(todo[i], parts[i]) for i in live}
    ears = vo.check([todo[i] for i in live], [parts[i] for i in live], [takes[i] for i in live], dst, _part(tell, 0.85, 0.94))
    natural = {i: takes[i].seconds for i in live}
    speed = {i: db.speed_for(natural[i], ss[i]) for i in live}
    length = lambda i: natural[i] / speed[i]
    for i in live:  # in order: a line that gets shorter lets the next one start in time
        at = dict(zip(live, db.schedule([ss[k] for k in live], [length(k) for k in live], [speed[k] for k in live])))[i]
        if at.over > 0.12 or at.late > db.LATE:
            speed[i] = max(speed[i], min(db.FASTEST, natural[i] / max(0.3, ss[i].limit - at.start)))
    made = {i: _dubbed(texts[i], voice[i], parts[i], vo.paced(takes[i], speed[i]), speed[i], dst) for i in live}
    placed = dict(zip(live, db.schedule([ss[i] for i in live], [length(i) for i in live], [speed[i] for i in live])))
    tight = [i for i in live if placed[i].over > 0.12 or placed[i].late > db.LATE or speed[i] > db.NATURAL + 0.02]
    hints = {i: _shorter(folder, ss[i], texts[i], dst, natural[i], _part(tell, 0.94, 0.97)) for i in tight}

    # ---- the new timeline
    with st.edit(f"dub {title} to {tr.LANGS[dst]}") as live_doc:
        new_sid = f"{sid}-{dst.lower()}"
        if new_sid in live_doc.sequences and not replace:
            k = 2
            while f"{new_sid}-{k}" in live_doc.sequences:
                k += 1
            new_sid = f"{new_sid}-{k}"
        out = _build(live_doc, base, new_sid, name or f"{title} ({tr.LANGS[dst]})", keep, rest, ss, made, placed, mix, src, dst, folder, captions)
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    doubt = [{"n": i, **d, "t": round(placed[i].start + d["t"], 2)} for i in live for d in made[i].doubt]
    data: dict[str, Any] = {
        **out, "from": src, "to": dst, "speakers": {k or "one voice": {"voice": eleven.line(every[part_of[k]]), **_sounds(sort[k])} for k in who}, **ask,
        "lines": [{"n": i, "t0": placed[i].start, "seconds": round(length(i), 2), **({"speaker": ss[i].speaker} if ss[i].speaker else {}), "original": ss[i].text, "text": texts[i], **({"speed": round(speed[i], 2)} if abs(speed[i] - 1) > 0.01 else {}), **({"late": placed[i].late} if placed[i].late > 0.05 else {})} for i in live][:80],
    }  # fmt: skip
    if skipped := [i for i in range(len(ss)) if i not in live]:
        data["silent"] = {"lines": skipped, "note": "no text was given for them, so nobody speaks there"}
    if tight:
        data["does_not_fit_well"] = [{"n": i, "text": texts[i], "speed": round(speed[i], 2), **({"runs_over_by": placed[i].over} if placed[i].over > 0.12 else {}), **_room(ss[i], texts[i], natural[i]), **({"shorter": hints[i]} if hints[i] else {})} for i in tight]
        data["shorter_is"] = "a machine's suggestion: read whether it still says the same, then pass it (or a better one) in lines"
    data["characters"] = price.reply()
    data["check"] = vo.report(ears, doubt)
    data["how_to_use"] = (
        f"Look and listen: view and listen with sequence='{new_sid}'. Change lines with dub(..., lines={{\"3\": \"shorter text\"}}, replace=true); only changed lines are paid for. "
        "The translation is a machine's unless you gave it: read it. A person who speaks the language should listen once."
    )
    return data


def _sounds(v: tuple[str | None, float | None, bool]) -> dict[str, Any]:
    how = {} if v[0] is None else {"sounds": v[0] if v[2] else f"{v[0]}, not sure"}
    return {**how, **({"pitch_hz": round(v[1])} if v[1] else {})}


def _room(s: db.Sentence, text: str, natural: float | None) -> dict[str, Any]:
    if not natural:
        return {}
    fits = natural <= s.slot * db.NATURAL
    return {"fits": fits, **({} if fits else {"max_characters": db.characters(s.slot * db.NATURAL * 0.97, text, natural)})}


def _shorter(folder: Path, s: db.Sentence, text: str, dst: str, natural: float, tell: Tell) -> str | None:
    """A shorter wording to consider, as close to the time there is as possible."""
    limit = db.characters(s.slot * db.NATURAL * 0.97, text, natural)
    f = folder / f"shorter-{_key(text, dst, limit)}.json"
    if not f.exists():
        tell(0.5, "looking for shorter wordings")
        f.write_text(json.dumps([*db.tighter(text, dst), tr.shorten(text, dst, limit), tr.shorten(text, dst, max(8, int(limit * 0.8)))], ensure_ascii=False))
    good = [t for t in json.loads(f.read_text()) if 0.3 * len(text) < len(t) < 0.97 * len(text)]
    fitting = [t for t in good if len(t) <= limit]
    return max(fitting, key=len) if fitting else min(good, key=len, default=None)


def _build(
    doc: Project, base: Sequence, sid: str, name: str, keep: list[tuple[Track, Clip]], rest: list[tuple[Track, Clip, float, str]], ss: list[db.Sentence], made: dict[int, db.Dub],
    placed: dict[int, db.Placed], mix: np.ndarray, src: str, dst: str, folder: Path, captions: str | bool,
) -> dict[str, Any]:
    from ..ops.registry import Ed
    from ..ops.structure import duplicate
    from ..ops.text import captions as add_captions

    seq, names = duplicate(base, sid, name)
    talk = {names[c.id] for _, c in keep}
    for t in seq.tracks:
        for c in t.clips:
            if c.id in talk:
                c.audio.mute = True
    taken = {t.id for t in seq.tracks}

    def track(prefix: str, title: str, bus: str) -> Track:
        n = 1
        while f"{prefix}{n}" in taken:
            n += 1
        taken.add(f"{prefix}{n}")
        t = Track(id=f"{prefix}{n}", type="audio", name=title, bus=bus)
        seq.tracks.append(t)
        return t

    def attach(path: str, title: str, tags: list[str], origin: str | None) -> Asset:
        a = next((q for q in doc.assets.values() if q.path == path), None)
        if a is None:
            a = probe(path)
            doc.assets[a.id] = a
        a.name, a.tags, a.derived_from = title, tags, origin
        return a

    # the sound without the voice, at the place and through the track settings it had
    beds: dict[str, Track] = {}
    for t, c, at, path in rest:
        a = attach(path, f"{(doc.assets[c.asset].name if c.asset in doc.assets else c.name) or c.id}, without voice", ["stem", "dub"], c.asset)
        if t.id not in beds or overlaps(beds[t.id], at, at + a.duration):
            beds[t.id] = track("bg", f"Background of {t.name or t.id}", "ambience")
            beds[t.id].gain_db, beds[t.id].pan, beds[t.id].audio_fx = t.gain_db, t.pan, [f.model_copy(deep=True) for f in t.audio_fx]
        beds[t.id].clips.append(Clip(kind="audio", asset=a.id, start=max(0.0, at), duration=a.duration, name="Background"))

    # one track per speaker, as loud as the voice it replaces
    gains = {t.id: float(t.gain_db) for t, _ in keep if isinstance(t.gain_db, (int, float))}
    shift = float(np.mean(list(gains.values()))) if gains else 0.0
    booth: dict[str, Track] = {}
    level: dict[str, float] = {}
    for s in ss:
        if s.speaker not in level:
            was = _level(np.concatenate([mix[int(q.t0 * SR) : int(q.t1 * SR)] for q in ss if q.speaker == s.speaker]))
            level[s.speaker] = -21.0 if was is None else was
    for i, d in sorted(made.items()):
        s = ss[i]
        path = str(folder / f"{dst}-{i:03d}-{hashlib.sha1(d.y.tobytes()).hexdigest()[:16]}.wav")
        if not Path(path).exists():
            write_wav(path, np.stack([d.y, d.y], 1))
        a = attach(path, f"{dst.upper()} {i:02d}{' ' + s.speaker if s.speaker else ''}: {' '.join(d.text.split()[:5])}", ["voice", "tts", "dub"], None)
        tx.save(doc, a.id, asr.pack([{**w, **({"speaker": s.speaker} if s.speaker else {})} for w in d.words], dst.split("-")[0], f"elevenlabs:{d.voice}", translated_from=src, original=s.text))
        if s.speaker not in booth:
            booth[s.speaker] = track("dub", f"Dub {s.speaker}".strip(), "dialogue")
        now = _level(np.stack([d.y, d.y], 1))
        gain = 0.0 if now is None else float(np.clip(level[s.speaker] - now + shift, -24, 18))
        c = Clip(kind="audio", asset=a.id, start=snap(placed[i].start, seq.fps), duration=max(1 / seq.fps, a.duration), name=f"{i}: {d.text[:40]}", audio={"gain_db": round(gain, 1)})  # type: ignore[arg-type]
        prev = booth[s.speaker].clips[-1] if booth[s.speaker].clips else None
        if prev and c.start < prev.end:  # rounding to whole frames
            c.start = prev.end
        booth[s.speaker].clips.append(c)
    last = max((c.end for t in booth.values() for c in t.clips), default=0.0)
    longer = last - base.end()
    doc.sequences[sid] = seq

    shown = [c for t in seq.tracks for c in t.clips if c.kind == "captions" and c.captions]
    if captions is False:
        for t in seq.tracks:
            t.clips = [c for c in t.clips if c not in shown]
        shown = []
    for c in shown:
        was = c.captions
        assert was
        look = {"style": captions, "overrides": {}} if isinstance(captions, str) else {}
        c.captions = CaptionSpec.model_validate({**was.model_dump(mode="json"), **look, "source": "timeline", "lang": None, "tracks": None, "words": [], "cues": [], "keywords": [], "keep": [], "breaks": []})
    out: dict[str, Any] = {"sequence": sid, "name": name, "duration": round(seq.end(), 2)}
    if shown:
        out["captions"] = {"in": dst, "clips": [c.id for c in shown], "note": "the captions that were there now follow the new voice; their keywords were dropped"}
    elif captions:
        ed = Ed(doc, seq)
        r = add_captions(ed, style=captions if isinstance(captions, str) else "clean")
        out["captions"] = {"in": dst, "clips": [r.get("clip")], "style": captions if isinstance(captions, str) else "clean"}
    out["background"] = f"{len(rest)} of {len(keep)} clips keep their music, effects and room under the new voice" if rest else "the originals held nothing but voice"
    titles = [{"clip": c.id, "text": c.text.text[:80]} for t in seq.tracks for c in t.clips if c.kind == "text" and c.text and re.search(r"[^\W\d_]{2}", c.text.text)]
    if titles:
        out["titles_still_in_the_old_language"] = titles[:20]
    if longer > 0.05:
        out["longer_by"] = round(longer, 2)
    return out
