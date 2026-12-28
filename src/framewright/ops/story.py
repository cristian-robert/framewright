"""Operations that follow the words and the sound: building an edit from a script, repairing a spot in the sound."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Asset, AudioFx, AudioProps, Clip, Marker, Track
from ..core.spoken import is_word
from ..core.timecode import fmt, parse_time, snap
from . import clips as cl
from .registry import Ed, linked_sound, op

SURE = 0.78  # below this a match is reported as uncertain


# --------------------------------------------------------------------------- script to timeline


def _room(words: list[dict[str, Any]], i: int, j: int, length: float) -> tuple[float, float]:
    """The silence around words[i:j]: from the end of the word before to the start of the word after."""
    return (words[i - 1]["t1"] if i else 0.0), (words[j]["t0"] if j < len(words) else max(length, words[-1]["t1"]))


def _cut(a: float, b: float, lo: float, hi: float, air: float, fps: float, begin: float | None = None) -> tuple[float, float]:
    """(source start, length on the frame grid) around speech a..b with air at both ends, staying clear of the words at lo and hi.
    begin: a start that is already decided."""
    start, end = max(a - 0.4 * air, (a + lo) / 2) if begin is None else begin, min(b + 0.6 * air, (b + hi) / 2)
    n = max(1, round((end - start) * fps))
    for k in (n, n + 1, n - 1, n + 2):  # the first length on the grid that fits between the neighbours
        d = k / fps
        first, last = (max(lo, b - d), min(a, hi - d)) if begin is None else (begin, begin)
        s = min(max(start, first), last)
        if first <= last + 1e-6 and b - 1e-6 <= s + d <= hi + 1e-6:
            return round(s, 6), d
    return round(start, 6), n / fps


def _voice_track(ed: Ed) -> Track:
    tr = next((t for t in ed.seq.tracks if t.type == "audio" and t.bus == "dialogue" and not t.locked), None)
    if tr is None:
        n = 1
        while any(t.id == f"a{n}" for t in ed.seq.tracks):
            n += 1
        tr = Track(id=f"a{n}", type="audio", name="Voice", bus="dialogue")
        ed.seq.tracks.append(tr)
    return tr


def _spare(ed: Ed, main: Track, a: float, b: float, made: list[Track]) -> Track:
    """A track for unused takes, above the main one, with room between a and b."""
    for t in made:
        if t.type == main.type and not tl.overlaps(t, a, b):
            return t
    n = 2
    while any(t.id == f"takes{n}" for t in ed.seq.tracks):
        n += 1
    tr = Track(id=f"takes{n}", type=main.type, name=f"Takes {n}", bus=main.bus)
    at = ed.seq.tracks.index(made[-1] if made and made[-1].type == main.type else main)
    ed.seq.tracks.insert(at + 1, tr)
    made.append(tr)
    return tr


@op("story")
def assemble_script(
    ed: Ed, script: str | list[str], assets: list[str] | str | None = None, at: Any = None, track: str | None = None, air: float = 0.3, alternatives: int = 0,
    pick: dict[str, int] | None = None, min_score: float = 0.6,
) -> dict[str, Any]:
    """Build the edit from a script: finds each line in the transcripts of the assets, takes the best take (complete and clean before broken
    off; the later one among equals) and puts the takes on the main track in script order. script: one line per row or a list; one block of
    text is split at its sentences; "ANNA: ..." names the speaker, (directions), [notes] and # headings are skipped.
    assets: default all that have a transcript, in order of recording. air: seconds of the recording's own silence between two lines; lines
    that were said in one go stay in one go. alternatives: that many other takes per line, as disabled clips on tracks above.
    pick: {"3": 2} uses take 2 of line 3 as numbered in an earlier answer (undo first, then run again). Lines without a match leave a todo
    marker. Misheard words are tolerated: read "changed", "missing" and "extra" of each line. dry_run=true on edit only reports."""
    from ..ai import _story_match as sm

    refs = [assets] if isinstance(assets, str) else assets
    use = [ed.asset(a) for a in refs] if refs else [a for a in ed.doc.assets.values() if a.kind in ("video", "audio") and tx.path_for(ed.doc, a.id).exists()]
    if not use:
        raise UserError("No asset has a transcript, and lines are found by what is said", "Run media_transcribe first")
    texts = {a.id: tx.load(ed.doc, a.id) for a in use}
    bare = [a.id for a in use if not (texts[a.id] or {}).get("words")]
    if bare and (refs or len(bare) == len(use)):
        raise UserError(f"No transcribed speech in {', '.join(bare)}", f"Run media_transcribe(assets={bare}), or leave them out")
    speech = [sm.Speech(a.id, texts[a.id]["words"], n) for n, a in enumerate(use) if a.id not in bare]  # type: ignore[index]
    lines, skipped = sm.script_lines(script, {w["speaker"] for s in speech for w in s.words if w.get("speaker")})
    if not lines:
        raise UserError("The script has no lines to say", "Give the spoken text, one line per row")
    takes = [[t for t in sm.find_takes(line, speech) if t.score >= min(0.3, min_score)] for line in lines]
    good = [[t for t in found if t.score >= min_score] for found in takes]
    for key, k in (pick or {}).items():
        n = int(key) if str(key).isdigit() else 0
        if not 1 <= n <= len(lines) or not 1 <= k <= len(good[n - 1]):
            raise UserError(f"pick {key!r}: {k} does not exist", f"Line {key} has {len(good[n - 1])} takes" if 1 <= n <= len(lines) else f"Lines run from 1 to {len(lines)}")
    chosen = sm.choose(lines, [[g[pick[str(n)] - 1]] if pick and str(n) in pick else g for n, g in enumerate(good, 1)], min_score)
    if not any(chosen):
        best = max((t for f in takes for t in f), key=lambda t: t.score, default=None)
        raise UserError("None of the lines is said in these recordings" + (f"; the nearest is {best.heard[:80]!r} ({best.score:.2f})" if best else ""), "Check the assets and the language, or lower min_score")

    of = {a.id: a for a in use}
    words = {s.asset: s.words for s in speech}
    start = ed.time(at) if at is not None else None
    main: dict[str, Track] = {}
    for kind in {_kind(of[t.asset]) for t in chosen if t}:
        main[kind] = ed.track(track) if track else _voice_track(ed) if kind == "audio" else tl.append_track(ed.seq, "video") or tl.free_track(ed.seq, 0, 1, "video")
    now = first = start if start is not None else max((c.end for t in main.values() for c in t.clips), default=0.0)
    report: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    spare: list[Track] = []
    before: Any = None
    cut_at: float | None = None  # where the source of the line before was left, when the next one goes straight on
    for line, t, found in zip(lines, chosen, good):
        if t is None:
            near = next(iter(takes[line.n - 1]), None)
            ed.seq.markers.append(Marker(t=snap(now, ed.fps), kind="todo", color="#FF453A", name=f"Line {line.n} missing", note=line.text))
            lost.append({"line": line.n, "text": line.text[:120], "at": round(now, 2), **({"nearest": f"{near.heard[:80]} ({near.score:.2f}, {near.asset} {near.t0:.1f} s)"} if near else {})})
            before, cut_at = None, None
            continue
        a, ws = of[t.asset], words[t.asset]
        lo, hi = _room(ws, t.i, t.j, a.duration)
        src, d = _cut(t.t0, t.t1, lo, hi, air, ed.fps, cut_at)
        nxt = chosen[line.n] if line.n < len(lines) else None
        cut_at = None
        if nxt and nxt.asset == t.asset and nxt.i == t.j and nxt.t0 - t.t1 <= max(0.8, 2 * air):  # said in one go: cut in the pause and lose nothing
            d = max(1, round(((t.t1 + nxt.t0) / 2 - src) * ed.fps)) / ed.fps
            cut_at = round(src + d, 6)
        r = _place(ed, a, src, d, main[_kind(a)], now, f"Line {line.n}")
        row: dict[str, Any] = {"line": line.n, "clip": r, "at": round(now, 2), "from": f"{a.id} {t.t0:.2f}-{t.t1:.2f}", "score": round(t.score, 2), "why": "your pick" if pick and str(line.n) in pick else sm.reason(line, t, [q for q in takes[line.n - 1] if q.score >= min_score or sm.broken_off(line, q)], before)}
        if t.score < 0.995:
            row["heard"] = t.heard[:160]
        for k in ("missing", "extra"):
            if getattr(t, k):
                row[k] = getattr(t, k)[:12]
        if t.changed:
            row["changed"] = [f"{p} -> {q}" for p, q in t.changed[:8]]
        others = [q for q in found if q is not t]
        if others:
            row["takes"] = [f"{n}: {q.asset} {q.t0:.2f}-{q.t1:.2f} {q.score:.2f}" + (" (used)" if q is t else "") for n, q in enumerate(found[:6], 1)]
        for q in others[: max(0, alternatives)]:
            b = of[q.asset]
            s2, d2 = _cut(q.t0, q.t1, *_room(words[q.asset], q.i, q.j, b.duration), air, ed.fps)
            tr = _spare(ed, main[_kind(b)] if _kind(b) in main else _voice_track(ed), now, now + d2, spare)
            row.setdefault("alternatives", []).append(_place(ed, b, s2, d2, tr, now, f"Line {line.n} take {found.index(q) + 1}", False))
        report.append(row)
        now, before = snap(now + d, ed.fps), t
    out: dict[str, Any] = {"lines": len(lines), "placed": len(report), "start": round(first, 2), "end": round(now, 2), "takes_used": report}
    if lost:
        out["not_found"] = lost
        ed.warn(f"{len(lost)} of {len(lines)} lines have no good match; a todo marker shows where each belongs")
    unsure = [r["line"] for r in report if r["score"] < SURE]
    if unsure:
        out["check"] = unsure
        ed.warn(f"Low confidence: line {', '.join(map(str, unsure))}. Compare 'heard' with the script and listen")
    if skipped:
        out["skipped"] = skipped[:12]
    if spare:
        out["alternatives_on"] = [t.id for t in spare]
        out["to_swap"] = "Disabled clips above. Undo and run again with pick to use another take, so that the lines after it move along."
    return out


def _kind(a: Asset) -> str:
    return "audio" if a.kind == "audio" else "video"


def _place(ed: Ed, a: Asset, src: float, d: float, tr: Track, at: float, name: str, enabled: bool = True) -> str:
    r = cl.add(ed, asset=a.id, kind=_kind(a), track=tr.id, at=at, src_in=src, duration=d, name=name, enabled=enabled)
    return r["clip"]


# --------------------------------------------------------------------------- repairing the sound


def _heard_at(ed: Ed, a: float, b: float) -> list[tuple[Track, Clip]]:
    """Clips that can be heard between two sequence times."""
    solo = any(t.solo for t in ed.seq.tracks)
    out = []
    for t in ed.seq.tracks:
        if t.muted or solo and not t.solo:
            continue
        for c in t.clips:
            sound = c.kind == "sequence" or c.kind in ("video", "audio") and c.asset and (ed.asset(c.asset).has_audio or ed.asset(c.asset).kind == "audio")
            if sound and c.enabled and not c.audio.mute and c.start - c.audio.lead < b and c.end + c.audio.tail > a:
                out.append((t, c))
    return out


def _listen(ed: Ed, tr: Track, c: Clip, a: float, b: float, fx: list[AudioFx]) -> tuple[np.ndarray, int]:
    """The clip's sound from clip time a to b with these effects only, and the sample at which clip time a falls."""
    from ..audio.engine import AudioEngine
    from ..audio.source import SR

    a, b = max(a, -c.audio.lead), min(b, c.duration + c.audio.tail)
    q = c.model_copy(deep=True)
    q.transition_in = q.transition_out = None
    q.audio = AudioProps(keep_pitch=c.audio.keep_pitch, pitch=c.audio.pitch, channel=c.audio.channel, stream=c.audio.stream, lead=max(0.0, -a), tail=max(0.0, b - c.duration), fx=fx)
    head, tail = max(0.0, a), max(0.0, c.duration - b)
    n = tl.tail_cut(tl.head_cut(q, head, ed.fps), tail) if head or tail else q
    n.start = 10.0  # away from zero, so that a lead is not cut off
    got = AudioEngine(ed.doc).clip_audio(ed.seq, Track(id="_", type=tr.type, clips=[n]), n)
    return (got[1] if got else np.zeros((0, 2), np.float32)), round(a * SR)


@op("story")
def repair_sound(
    ed: Ed, t0: Any, t1: Any, f0: float | None = None, f1: float | None = None, clip: str | None = None, strength: float = 1.0, time: Literal["timeline", "clip"] = "timeline",
) -> dict[str, Any]:
    """Take a cough, phone ring, chair squeak or click out of a clip's sound: the box between t0 and t1 (seconds) and f0 and f1 (Hz) is
    redrawn from the sound around it, everything outside the box stays as it was. Leave f0 and f1 out to use the frequencies that stand out
    from the surroundings. Find the box with listen(start, end): it draws a spectrogram; leave 0.02 s of room at both ends.
    time="clip" counts t0 and t1 from the start of the clip. strength 0.7 leaves the sound 10 dB down instead of removing it.
    The repair belongs to the clip and follows trims, splits, moves and speed changes. Words inside the box are lost where they share its
    frequencies, so keep the box tight. Undo one with op remove_audio_effect(effect=<id>)."""
    from ..audio import fx_spectral as sp
    from ..audio.source import SR

    if not 0 < strength <= 1:
        raise UserError(f"strength {strength:g} is outside 0..1", "1 removes the sound, 0.7 leaves it 10 dB down")
    if f0 is not None and f1 is not None and f1 - f0 < 20:
        raise UserError(f"The box is empty: f0={f0:g}, f1={f1:g} Hz", "f1 must be at least 20 Hz above f0")
    whole = ed.find(clip) if clip else None
    if time == "clip" and not whole:
        raise UserError("time='clip' needs a clip", "Give clip, or use times of the timeline")
    zero = whole[1].start if whole and time == "clip" else 0.0
    span = whole[1].duration if whole and time == "clip" else ed.seq.end()
    a, b = (ed.said(v).t if is_word(v) else zero + parse_time(v, ed.fps, span) for v in (t0, t1))
    if b - a < 0.01:
        raise UserError(f"The box is {max(0.0, b - a) * 1000:.0f} ms long", "t1 must be at least 0.01 s after t0")
    if b - a > 10:
        raise UserError(f"The box is {b - a:.1f} s long, and only copies of its surroundings could fill it", "Repair shorter spots; for steady noise use audio effect denoise or media_tool enhance_speech")
    hits = _heard_at(ed, a, b)
    if whole:
        mine = {whole[1].id, *(q.id for _, q in linked_sound(ed, whole[1]))}
        hits = [h for h in hits if h[1].id in mine]
    if not hits:
        raise UserError(f"No sound between {fmt(a)} and {fmt(b)}" + (f" in {whole[1].id}" if whole else ""), "Times are sequence seconds; time='clip' counts from the start of the clip")
    if len({t.id for t, _ in hits}) > 1:
        raise UserError(f"Several tracks sound between {fmt(a)} and {fmt(b)}: {', '.join(f'{c.id} on {t.id} ({t.name})' for t, c in hits)}", "Say which with clip")
    done = []
    for tr, c in hits:
        p, q = a - c.start, b - c.start
        kept = [e for e in c.audio.fx if e.type == "spectral_repair"]
        was, zero_at = _listen(ed, tr, c, p - 1.6, q + 1.6, kept)
        i, j = max(0, round(p * SR) - zero_at), min(len(was), round(q * SR) - zero_at)
        if j - i < 0.005 * SR:
            continue
        lo, hi = f0, f1
        if lo is None or hi is None:
            found = sp.find_band(was, SR, i, j)
            if found is None:
                raise UserError(f"Nothing between {fmt(a)} and {fmt(b)} stands out from what is around it", "Check the times with listen(start, end), or give f0 and f1")
            lo, hi = lo if lo is not None else round(found[0]), hi if hi is not None else round(found[1])
            if hi - lo < 20:
                raise UserError(f"The box is empty: f0={lo:g}, f1={hi:g} Hz", "Give both f0 and f1")
        fx = AudioFx(type="spectral_repair", params={"box": {"kf": [{"t": round(p, 6), "v": 0}, {"t": round(q, 6), "v": 1}]}, "f0": float(lo), "f1": float(hi), "strength": float(strength)})
        at = max((n + 1 for n, e in enumerate(c.audio.fx) if e.type == "spectral_repair"), default=0)
        c.audio.fx.insert(at, fx)  # before everything else, or a reverb would have spread the sound already
        now = sp.heal(was, SR, (p * SR - zero_at, q * SR - zero_at), lo, hi, strength)
        lv = sp.box_levels(was, now, SR, i, j, lo, hi)
        ed.touched.append(c.id)
        done.append({"clip": c.id, "effect": fx.id, "seconds": [round(a, 3), round(b, 3)], "hz": [round(lo), round(hi)], **{k: v for k, v in lv.items() if k not in ("start_db", "end_db")}})
        if "around_db" in lv:
            for side, end, name in (("start_db", a, "starts before t0"), ("end_db", b, "goes on after t1")):
                if lv[side] > lv["around_db"] + 9 and lv[side] > lv["was_db"] - 26:
                    ed.warn(f"The sound {name} ({fmt(end)}): there it is still {lv[side] - lv['around_db']:.0f} dB above its surroundings. Undo and widen the box by about 0.03 s")
        else:
            ed.warn(f"{c.id} has almost nothing around the box to fill it from; the spot will be quiet")
    if not done:
        raise UserError("The box only touches the edge of a clip", "Check the times with listen(start, end)")
    said = [w.text for w in tx.timeline_words(ed.doc, ed.seq) if w.t0 < b - 0.03 and w.t1 > a + 0.03] if any(d["hz"][0] < 4000 and d["hz"][1] > 300 for d in done) else []
    return {"repaired": done, **({"words_in_box": said[:20]} if said else {})}

