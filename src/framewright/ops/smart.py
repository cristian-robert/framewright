"""Multi-step edits: beats, montage, reframing, multicam, punch-ins, sound effects."""

from __future__ import annotations

import math
import json
from typing import Any, Literal

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Clip, Track
from ..core.paths import projects_dir
from ..core.spoken import is_word
from ..core.timecode import fmt, parse_time, snap
from . import clips as cl
from .registry import Ed, new_clip, op


def sidecar(ed: Ed, asset_id: str, tool: str) -> Any | None:
    f = projects_dir() / ed.doc.id / "analysis" / asset_id / f"{tool}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _beats(ed: Ed, music: str | None, every: int, downbeats: bool) -> list[float]:
    """Beat times in sequence time, from the analysed music clip."""
    cand = [(t, c) for t in ed.seq.tracks for c in t.clips if c.kind == "audio" and (music is None or music in (c.id, c.asset))]
    for _, c in cand:
        d = sidecar(ed, c.asset or "", "beat_detect")
        if d:
            src = d.get("downbeats") if downbeats and d.get("downbeats") else d["beats"]
            out = [c.start + (b - c.src_in) / c.retime.speed for b in src if c.src_in <= b <= c.src_in + tl.source_span(c)]
            return [round(b, 4) for b in out[::max(1, every)]]
    marks = [m.t for m in ed.seq.markers if m.kind == "beat"]
    if marks:
        return marks[::max(1, every)]
    raise UserError("No beats known", "Put music on an audio track and run media_tool beat_detect on it, or add markers with kind='beat'")


@op("smart")
def beat_sync(ed: Ed, every: int = 2, track: str | None = None, music: str | None = None, downbeats: bool = False, mode: Literal["cuts", "markers"] = "cuts") -> dict[str, Any]:
    """Line the cuts of a video track up with the music: each clip is trimmed or extended so the next cut lands on a beat.
    every: use each n-th beat. mode="markers" only adds beat markers."""
    beats = _beats(ed, music, every, downbeats)
    if mode == "markers":
        from ..core.model import Marker

        ed.seq.markers = [m for m in ed.seq.markers if m.kind != "beat"] + [Marker(t=snap(b, ed.fps), kind="beat", color="#FF9F0A") for b in beats]
        return {"markers": len(beats)}
    tr = ed.main(track)
    tl.close_gaps(tr, ed.fps)
    t = tr.clips[0].start if tr.clips else 0.0
    pool = [b for b in beats if b > t + 2 / ed.fps]
    off = 0
    for i, c in enumerate(list(tr.clips)):
        want = c.duration
        ahead = [b for b in pool if b > t + 4 / ed.fps]
        if not ahead:
            c.start = snap(t, ed.fps)
            t = c.end
            continue
        room = tl.max_duration(ed.doc, c)
        ok = [b for b in ahead if b - t <= room + 1e-3] or ahead[:1]
        end = min(ok, key=lambda b: abs(b - t - want))
        dur = snap(end, ed.fps) - snap(t, ed.fps)
        if dur > room + 1e-3:
            ed.warn(f"{c.id} has only {room:.2f}s of source; its cut misses the beat")
            dur = snap(room, ed.fps)
            off += 1
        n = tl.tail_cut(c, c.duration - dur)
        n.start = snap(t, ed.fps)
        tr.clips[i] = n
        ed.touched.append(n.id)
        t = n.end
    return {"track": tr.id, "clips": len(tr.clips), "off_beat": off, "duration": round(ed.seq.end(), 2)}


def _append(ed: Ed, first: Any) -> Track:
    return tl.append_track(ed.seq, ed.asset(first if isinstance(first, str) else first["asset"]).kind) or ed.main()


@op("smart")
def montage(ed: Ed, assets: list[Any], at: Any = None, track: str | None = None, each: float = 2.0, total: Any = None, transition: str | None = None, transition_duration: float | None = None, on_beat: bool = False, every: int = 2, fit: Literal["cover", "contain"] = "cover", motion: bool = True) -> dict[str, Any]:
    """Build a sequence of shots from many assets. assets: ids, or {asset, src_in, src_out/duration}. each: seconds per shot, or total to
    spread over a length, or on_beat to cut on the music. motion gives photos a slow zoom with alternating direction."""
    tr = ed.main(track) if track or at is not None or not assets else _append(ed, assets[0])
    t = ed.time(at) if at is not None else max((c.end for c in tr.clips), default=0.0)
    n = len(assets)
    if not n:
        raise UserError("montage needs assets")
    d = parse_time(total, ed.fps) / n if total is not None else each
    beats = [b for b in _beats(ed, None, every, False) if b > t + 2 / ed.fps] if on_beat else []
    ids = []
    for i, a in enumerate(assets):
        q = {"asset": a} if isinstance(a, str) else dict(a)
        length = parse_time(q.pop("duration"), ed.fps) if "duration" in q else d
        if beats:
            nxt = next((b for b in beats if b > t + min(length, d) * 0.6), None)
            if nxt:
                length = snap(nxt, ed.fps) - t
        asset = ed.asset(q["asset"])
        extra: dict[str, Any] = {"fit": fit}
        if asset.duration and "src_out" not in q and "src_in" not in q and asset.duration > length * 1.6:
            q["src_in"] = round(min(asset.duration - length, asset.duration * 0.25), 3)
        if asset.kind == "image" and motion:
            z = 1.12
            extra["scale"] = {"from": 1.0, "to": z, "ease": "in_out_sine"} if i % 2 == 0 else {"from": z, "to": 1.0, "ease": "in_out_sine"}
            if i % 4 > 1:
                extra["x"] = {"from": "48%", "to": "52%", "ease": "in_out_sine"}
        r = cl.add(ed, track=tr.id, at=at if i == 0 and at is not None else t, **({} if "src_out" in q else {"duration": length}), **extra, **q)
        ids.append(r["clip"])
        t = r["end"]
    if transition and len(ids) > 1:
        from .looks import transition as put

        put(ed, type=transition, clip=ids[1:], duration=transition_duration)
    return {"clips": ids, "duration": round(ed.seq.end(), 2)}


def _path_at(keys: list[list[Any]], t: float) -> list[Any]:
    """The planned framing at any source time, so a clip that starts or ends in the middle of a move still makes that move."""
    ks = [[*q[:3], float(q[3]) if len(q) > 3 and q[3] else 1.0, *q[4:]] for q in keys]
    a = next((q for q in reversed(ks) if q[0] <= t), None)
    b = next((q for q in ks if q[0] > t), None)
    if a is None or b is None:
        return [t, *(a or b or ks[0])[1:4]]
    if len(a) > 4 and a[4] == "cut":
        return [t, *a[1:]]
    p = 0.5 - 0.5 * math.cos(math.pi * (t - a[0]) / max(1e-6, b[0] - a[0]))
    return [t, *(a[j] + (b[j] - a[j]) * p for j in (1, 2, 3))]


@op("smart")
def reframe(ed: Ed, clip: str | list[str] = "main", zoom: float = 1.0) -> dict[str, Any]:
    """Make clips follow their subject inside the current canvas shape, using media_tool reframe_path data for their asset."""
    done = []
    for _, c in ed.select(clip):
        if c.kind != "video" or not c.asset:
            continue
        d = sidecar(ed, c.asset, "reframe_path")
        if not d:
            raise UserError(f"No reframe data for {c.asset}", f"Run media_tool(tool='reframe_path', asset='{c.asset}', params={{'aspect': '{ed.seq.width}:{ed.seq.height}'}})")
        from ..core.retime import clip_time

        a = ed.asset(c.asset)
        W, H = ed.seq.width, ed.seq.height
        k = max(W / a.width, H / a.height) * zoom
        w, h = a.width * k, a.height * k
        lo, hi = tl.source_range(c)
        keys = d["keyframes"]
        inside = [q for q in keys if lo + 1e-3 < q[0] < hi - 1e-3]
        inside = [_path_at(keys, lo), *inside, *([_path_at(keys, hi)] if hi > lo + 1e-3 else [])]
        if all(abs(q[j] - inside[0][j]) < 1e-4 for q in inside for j in (1, 2, 3)):
            inside = inside[:1]
        xs, ys, ss = [], [], []
        for q in inside:
            t = clip_time(c, q[0])
            t = 0.0 if t is None else round(t, 4)
            z = float(q[3]) if len(q) > 3 and q[3] else 1.0
            x = W / 2 + max(-(w * z - W) / 2, min((w * z - W) / 2, (0.5 - q[1]) * w * z))
            y = H / 2 + max(-(h * z - H) / 2, min((h * z - H) / 2, (0.5 - q[2]) * h * z))
            hold = len(q) > 4 and q[4] == "cut"
            for lst, v in ((xs, x), (ys, y), (ss, z)):
                lst.append({"t": t, "v": round(v, 2 if lst is not ss else 4), "ease": "hold" if hold else "in_out_sine"})
        c.fit, c.size, c.background = "none", [round(w, 2), round(h, 2)], None
        one = len(xs) == 1
        c.transform.x = xs[0]["v"] if one else {"kf": xs}
        c.transform.y = ys[0]["v"] if one else {"kf": ys}
        c.transform.scale = ss[0]["v"] if one or all(s["v"] == ss[0]["v"] for s in ss) else {"kf": ss}
        ed.touched.append(c.id)
        done.append({"clip": c.id, "keys": len(xs)})
    if not done:
        raise UserError("No video clips there")
    return {"reframed": done}


@op("smart")
def multicam(ed: Ed, angles: list[Any], cuts: list[list[Any]] | None = None, audio_from: str | None = None, track: str | None = None, by_speaker: dict[str, str] | None = None, min_shot: float = 2.0) -> dict[str, Any]:
    """Cut between synced cameras. angles: [{asset, offset}] where offset = the angle's source time at timeline 0 (media_tool sync_offset
    gives it). cuts: [[time, angle index], ...]; or by_speaker={"S1": asset id, ...} to follow whoever talks (needs a transcript with
    speakers). audio_from: asset whose sound is used throughout."""
    an = [{"asset": ed.asset(a["asset"] if isinstance(a, dict) else a), "offset": float(a.get("offset", 0)) if isinstance(a, dict) else 0.0} for a in angles]
    length = min(a["asset"].duration - a["offset"] for a in an)
    main = ed.asset(audio_from) if audio_from else an[0]["asset"]
    if by_speaker:
        t = tx.load(ed.doc, main.id)
        if not t or not any(w.get("speaker") for w in t["words"]):
            raise UserError(f"{main.id} has no transcript with speakers", "Run media_transcribe, then media_tool diarize")
        off = next(a["offset"] for a in an if a["asset"].id == main.id)
        idx = {s: next(i for i, a in enumerate(an) if a["asset"].id == ed.asset(v).id) for s, v in by_speaker.items()}
        cuts = [[0.0, idx.get(t["words"][0].get("speaker"), 0)]]
        for ln in tx.text_lines(t["words"], every=1e9, gap=1e9):
            i = idx.get(ln.get("speaker", ""), cuts[-1][1])
            at = ln["t0"] - off - 0.15
            if i != cuts[-1][1] and at - cuts[-1][0] >= min_shot and ln["t1"] - ln["t0"] > 0.8:
                cuts.append([at, i])
    if not cuts:
        raise UserError("Give cuts=[[time, angle], ...] or by_speaker")
    tr = ed.main(track)
    if tr.clips and track is None and all(c.kind in tl.FILL for c in tr.clips):  # a backdrop that waits for its pictures
        tr = next((t for t in ed.seq.tracks[ed.seq.tracks.index(tr) + 1 :] if t.type == "video" and not t.clips), tr)
    if tr.clips:
        raise UserError(f"Track {tr.id} is not empty", "Use an empty track or sequence for the multicam cut")
    ed.pace(main)
    pts = sorted(([ed.time(c[0]), int(c[1]), c[0]] for c in cuts), key=lambda p: p[0])
    ids = []
    for (a, i, said), nxt in zip(pts, [*[p[0] for p in pts[1:]], length]):
        if nxt - a < 1 / ed.fps:
            continue
        q = an[i]
        c = new_clip(kind="video", asset=q["asset"].id, start=a, duration=round(snap(nxt, ed.fps) - a, 6), src_in=round(q["offset"] + a, 6), fit="cover", audio={"mute": True}, name=f"Angle {i + 1}")
        ed.tie(c, "start", said)
        ed.put(tr, c, "error")
        ids.append(c.id)
    off = next((a["offset"] for a in an if a["asset"].id == main.id), 0.0)
    au = tl.free_track(ed.seq, 0, length, "audio", 0)
    au.name, au.bus = "Dialogue", "dialogue"
    snd = new_clip(kind="audio", asset=main.id, start=0, duration=snap(length, ed.fps), src_in=max(0.0, off))
    ed.put(au, snd, "error")
    ed.touched += [*ids, snd.id]
    return {"shots": len(ids), "audio": snd.id, "duration": round(ed.seq.end(), 2)}


@op("smart")
def auto_zoom(ed: Ed, track: str | None = None, amount: float | None = None, style: Literal["punch", "smooth"] | None = None, every: Literal["sentence", "cut"] = "sentence", focus: list[float] | None = None, min_gap: float = 2.5) -> dict[str, Any]:
    """Keep a talking shot alive at sentence starts or at existing cuts. punch: every second one jumps 1.6 times closer; smooth: it is a slow push of
    6 %. Without style: punch where the footage has the pixels for it, else smooth. A person's size changes by a push of 3 to 8 % or by a step of
    1.6 and more; an amount between these reads as a mistake."""
    tr = ed.main(track)
    if style is None:
        small = [c for c in tr.clips if c.kind == "video" and c.asset and cl.picture_box(ed, c)[2] / max(1, ed.asset(c.asset).width) > 1.05]
        style = "smooth" if small or (amount is not None and amount < 1.1) else "punch"
    amount = amount if amount is not None else 1.6 if style == "punch" else 1.06
    if every == "sentence":
        ws = tx.timeline_words(ed.doc, ed.seq)
        if not ws:
            raise UserError("No transcript on the timeline", "Run media_transcribe, or use every='cut'")
        starts = [ws[0].t0] + [b.t0 for a, b in zip(ws, ws[1:]) if a.text[-1:] in ".?!…" or b.t0 - a.t1 > 0.6]
        cuts, last = [], -1e9
        for t in starts:
            if t - last >= min_gap:
                cuts.append(max(0.0, t - 0.06))
                last = t
    else:
        cuts = [c.start for c in tr.clips]
    n = 0
    for i, t in enumerate(cuts):
        if i % 2 == 0:
            continue
        end = cuts[i + 1] if i + 1 < len(cuts) else ed.seq.end()
        for c in list(tr.clips):
            a, b = max(t, c.start), min(end, c.end)
            if c.kind in ("video", "image") and b - a > 0.3:
                cl.zoom(ed, c.id, to=amount, start=a - c.start, end=b - c.start, focus=focus or [0.5, 0.42], style=style, hold=False)
                n += 1
    if not n:
        raise UserError("Nothing to zoom: too few sentences or cuts")
    return {"zooms": n}


@op("smart")
def sound(ed: Ed, name: str, at: Any, gain_db: float = -8, duration: float | None = None, params: dict[str, Any] | None = None, align: Literal["start", "peak", "end"] = "start", past_end: bool = False) -> dict[str, Any]:
    """Drop a synthesised sound effect (id from catalog(kind="sfx")) at one or several times or spoken words ("@publish"). align="end" makes a riser finish there,
    "peak" puts the loudest moment there. A tail that would outlast the picture is faded out at its end, unless past_end=true."""
    import numpy as np

    from ..audio.sfx import render_file
    from ..audio.source import SR, load
    from ..media.probe import probe

    p = render_file(name, {**(params or {}), **({"duration": duration} if duration else {})}, 0)
    a = next((q for q in ed.doc.assets.values() if q.path == str(p)), None)
    if a is None:
        a = probe(p)
        a.name, a.tags = f"SFX {name}", ["sfx"]
        ed.doc.assets[a.id] = a
    off = 0.0
    if align == "end":
        off = a.duration
    elif align == "peak":
        off = float(np.abs(np.asarray(load(a))).max(1).argmax()) / SR
    ids, faded = [], 0
    last = max((q.end for tr in ed.seq.tracks if tr.type == "video" for q in tr.clips if q.kind not in ("captions", "adjustment")), default=0.0)
    for t in at if isinstance(at, list) else [at]:
        s = (ed.said(t).t if is_word(t) else ed.time(t)) - off
        head = max(0.0, -s)
        c = new_clip(kind="audio", asset=a.id, start=snap(max(0.0, s), ed.fps), duration=max(1 / ed.fps, snap(a.duration - head, ed.fps)), src_in=head, audio={"gain_db": gain_db}, name=f"SFX {name}")
        if not past_end and c.start < last - 0.05 < c.end - 0.1:
            c.duration = max(1 / ed.fps, snap(last - c.start, ed.fps))
            c.audio.fade_out = round(min(0.5, c.duration * 0.5), 3)
            faded += 1
        tr = next((q for q in ed.seq.tracks if q.type == "audio" and q.bus == "sfx" and not tl.overlaps(q, c.start, c.end)), None)
        if tr is None:
            n = 1
            while any(q.id == f"fx{n}" for q in ed.seq.tracks):
                n += 1
            tr = Track(id=f"fx{n}", type="audio", name="SFX", bus="sfx")
            ed.seq.tracks.append(tr)
        ed.tie(c, "start", t, head - off)
        ed.put(tr, c, "error")
        ids.append(c.id)
    ed.touched += ids
    return {"clips": ids, "length": round(a.duration, 2), **({"faded_at_picture_end": faded} if faded else {})}


@op("smart")
def music(ed: Ed, asset: str, at: Any = 0, gain_db: float | None = None, duck: bool = True, fade_in: float = 0.5, fade_out: float = 2.0, src_in: Any = 0, loop: bool = True, until: Any = None) -> dict[str, Any]:
    """Lay a music bed under the video: trimmed or looped to length, faded, ducked to 17 dB under speech. gain_db left out: measured, so that
    the pauses have the music 9 dB under the voice (-14 when nobody speaks yet). It may come before the picture in the same edit, for
    example before a montage that cuts on its beats: its length is set when the batch is done."""
    a = ed.asset(asset)
    if a.kind != "audio" and not a.has_audio:
        raise UserError(f"{a.name} has no sound")
    t0 = ed.time(at)
    end = ed.time(until) if until is not None else ed.seq.end()
    s = parse_time(src_in, ed.fps, a.duration)
    first = end <= t0  # the picture comes later
    if first and until is not None:
        raise UserError(f"The music would end ({fmt(end)}) before it starts ({fmt(t0)})")
    if s >= a.duration - 0.05:
        raise UserError(f"src_in {s:.2f}s is past the end of {a.name} ({a.duration:.2f}s)")
    need = a.duration - s if first else end - t0
    c = new_clip(kind="audio", asset=a.id, start=t0, duration=snap(need, ed.fps), src_in=s, name="Music", audio={"gain_db": -14 if gain_db is None else gain_db, "fade_in": fade_in, "fade_out": min(fade_out, need / 2)})
    _long(ed, c, need, a.duration - s, loop, fade_out)
    tr = next((t for t in ed.seq.tracks if t.type == "audio" and t.bus == "music" and not tl.overlaps(t, c.start, c.end)), None)
    if tr is None:
        tr = tl.free_track(ed.seq, c.start, c.end, "audio", len(ed.seq.tracks))
        tr.bus, tr.name = "music", "Music"
    ed.tie(c, "start", at)
    ed.tie(c, "end", until)
    ed.put(tr, c, "error")
    ed.touched.append(c.id)
    out: dict[str, Any] = {"clip": c.id, "track": tr.id}
    if first:
        ed.last.append(lambda later: _picture_came(later, c.id, a.duration - s, loop, fade_out, gain_db, duck, out))
    return _level(ed, tr, c, gain_db, duck, out)


def _long(ed: Ed, c: Clip, need: float, there: float, loop: bool, fade_out: float) -> None:
    c.duration = snap(need, ed.fps)
    if need > there + 0.02:
        if loop:
            c.retime.loop = True
            ed.warn(f"Music is {there:.1f}s, looped to {need:.1f}s")
        else:
            c.duration = snap(there, ed.fps)
    c.audio.fade_out = min(fade_out, c.duration / 2)


def _picture_came(ed: Ed, cid: str, there: float, loop: bool, fade_out: float, gain_db: float | None, duck: bool, out: dict[str, Any]) -> None:
    """Music that was laid down first gets the length of the picture that followed it."""
    hit = ed.seq.find(cid)
    if hit is None:
        return
    tr, c = hit
    end = max((q.end for t in ed.seq.tracks if t.type == "video" for q in t.clips), default=0.0)
    if end <= c.start:
        ed.warn("There is no picture yet, so the music lies there at its whole length. When the picture is in: op trim with end=\"<its end>\", or remove this clip and run op music again")
        return
    _long(ed, c, end - c.start, there, loop, fade_out)
    ed.touched.append(c.id)
    _level(ed, tr, c, gain_db, duck, out)


def _level(ed: Ed, tr: Track, c: Clip, gain_db: float | None, duck: bool, out: dict[str, Any]) -> dict[str, Any]:
    from .audio import UNDER, bed_gap

    if gain_db is None and len(tr.clips) == 1 and (gap := bed_gap(ed, tr, False)) is not None:
        c.audio.gain_db = round(min(6.0, max(-40.0, -14 + gap - (UNDER - 8 if duck else UNDER))), 1)
    if duck:
        tr.duck = tr.duck or {"under": ["dialogue"], "target_db": UNDER}
    out |= {"gain_db": c.audio.gain_db, "ducked": bool(tr.duck), "until": round(c.end, 3)}
    if (now := bed_gap(ed, tr, True)) is not None:
        out["under_voice_db"] = now
        if gain_db is not None and now > UNDER + 5:
            ed.warn(f"The music ends {now:.0f} dB under the voice, hardly audible; 14 to 20 is usual. Leave gain_db out to have it measured")
    return out


@op("smart")
def split_scenes(ed: Ed, clip: str) -> dict[str, Any]:
    """Cut a clip at the scene changes found by media_tool scene_detect."""
    from ..core.retime import clip_time

    _, c = ed.find(clip)
    d = sidecar(ed, c.asset or "", "scene_detect")
    if not d:
        raise UserError(f"No scene data for {c.asset}", f"Run media_tool(tool='scene_detect', asset='{c.asset}') first")
    ts = [c.start + q for x in d["cuts"] for q in [clip_time(c, x)] if q is not None and 0.05 < q < c.duration - 0.05]
    if not ts:
        return {"cuts": 0}
    r = cl.split(ed, at=ts, clip=[c.id])
    return {"cuts": len(ts), **r}


