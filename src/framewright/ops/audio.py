"""Sound: levels, fades, ducking, effects, buses."""

from __future__ import annotations

from typing import Any, Literal

from ..audio import registry as reg
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import AudioFx, Clip, Retime, Track, new_id
from .clips import Ref
from .fields import tidy
from .registry import Ed, op


def make_fx(e: Any, fps: float, dur: float) -> AudioFx:
    d = {"type": e} if isinstance(e, str) else dict(e)
    fx = AudioFx.model_validate(tidy(d, fps, dur))
    spec = reg.get(fx.type)
    full = reg.resolve(spec, fx.params)
    fx.params = {k: v for k, v in full.items() if v != spec.params[k]["default"]}
    return fx


def _targets(ed: Ed, clip: Ref | None, track: str | None, bus: str | None, master: bool) -> list[tuple[str, list[AudioFx], Any]]:
    if master:
        return [("master", ed.seq.master_fx, None)]
    if bus:
        b = next((q for q in ed.seq.buses if q.name == bus), None)
        if b is None:
            from ..core.model import Bus

            b = Bus(name=bus)
            ed.seq.buses.append(b)
        return [(bus, b.fx, None)]
    if track:
        t = ed.track(track)
        return [(t.id, t.audio_fx, None)]
    if clip is None:
        raise UserError("Say where: clip, track, bus or master=true")
    return [(c.id, c.audio.fx, c) for _, c in ed.select(clip)]


@op("audio")
def add_audio_effect(ed: Ed, effect: Any, clip: Ref | None = None, track: str | None = None, bus: str | None = None, master: bool = False, params: dict[str, Any] | None = None, mix: float | None = None) -> dict[str, Any]:
    """Add an audio effect (id from catalog(kind="audio_effects")) to clips, a track, a bus or the master. params may include "preset"."""
    ids = {}
    kind = effect.get("type") if isinstance(effect, dict) else effect
    for name, chain, c in _targets(ed, clip, track, bus, master):
        e = effect if isinstance(effect, dict) else {"type": effect}
        fx = make_fx({**e, "params": {**e.get("params", {}), **(params or {})}}, ed.fps, c.duration if c else ed.seq.end() or 1)
        if mix is not None:
            fx.mix = mix
        chain.append(fx)
        ids[name] = fx.id
        if c:
            ed.touched.append(c.id)
    return {"effect": kind, "ids": ids}


@op("audio")
def remove_audio_effect(ed: Ed, effect: str = "all", clip: Ref | None = None, track: str | None = None, bus: str | None = None, master: bool = False) -> dict[str, Any]:
    """Remove audio effects by id, type or "all"."""
    n = 0
    for _, chain, c in _targets(ed, clip, track, bus, master):
        keep = [e for e in chain if effect != "all" and effect not in (e.id, e.type)]
        n += len(chain) - len(keep)
        chain[:] = keep
        if c:
            ed.touched.append(c.id)
    if not n:
        raise UserError(f"No audio effect {effect!r} there")
    return {"removed": n}


@op("audio")
def fade(ed: Ed, clip: Ref, audio_in: float | None = None, audio_out: float | None = None, video_in: float | None = None, video_out: float | None = None, curve: Literal["linear", "equal_power", "exp", "log", "s"] | None = None) -> dict[str, Any]:
    """Fade sound and/or picture in and out, in seconds."""
    from ..core.model import Transition

    hits = ed.select(clip)
    for _, c in hits:
        for v, f in ((audio_in, "fade_in"), (audio_out, "fade_out")):
            if v is not None:
                setattr(c.audio, f, max(0.0, min(v, c.duration)))
        if curve:
            c.audio.fade_curve = curve
        if video_in is not None:
            c.transition_in = Transition(type="crossfade", duration=min(video_in, c.duration), align=0, audio=False) if video_in > 0 else None
        if video_out is not None:
            c.transition_out = Transition(type="crossfade", duration=min(video_out, c.duration), audio=False) if video_out > 0 else None
        ed.touched.append(c.id)
    return {"clips": [c.id for _, c in hits]}


UNDER = 17.0  # dB of music under speech; 14 to 20 is the range people mix in


def bed_gap(ed: Ed, track: Track, ducked: bool) -> float | None:
    """How far the track is under the voice while somebody speaks, as mixed now; None without a voice or without sound on the track."""
    from ..audio.engine import AudioEngine, voice_over_music
    from ..core import transcript as tx

    seq = ed.seq.model_copy(deep=True)
    tr = next(t for t in seq.tracks if t.id == track.id)
    tr.bus = "music"
    if not ducked:
        tr.duck = None
    m = AudioEngine(ed.doc).mix(seq, master=False, stems=True, only=[t.id for t in seq.tracks if t is tr or t.bus not in ("music", "sfx", "ambience")])
    words = tx.timeline_words(ed.doc, ed.seq)
    if not words and not any(t.bus == "dialogue" and t.clips for t in seq.tracks):
        return None  # sound of footage that nobody transcribed: maybe a voice, maybe the street
    return voice_over_music(m, [(w.t0, w.t1) for w in words] if words else None)


@op("audio")
def duck(ed: Ed, track: str, under: list[str] | None = None, target_db: float = UNDER, amount_db: float | None = None, attack: float = 0.12, release: float = 0.5, hold: float = 0.35, threshold_db: float = -38, off: bool = False) -> dict[str, Any]:
    """Lower a track (usually music) automatically whenever others speak, until it is target_db under the voice (measured on the real
    sound, also after later changes; 14 to 20 is usual). amount_db: lower it by a fixed amount instead. under: tracks or buses to
    listen to; default "dialogue" = the dialogue bus and all video tracks without a bus."""
    t = ed.track(track)
    depth = {"target_db": target_db} if amount_db is None else {"amount_db": abs(amount_db)}
    t.duck = None if off else {"under": under or ["dialogue"], **depth, "attack": attack, "release": release, "hold": hold, "threshold_db": threshold_db}
    out: dict[str, Any] = {"track": t.id, "duck": t.duck}
    if t.duck and not under:
        out |= _duck_result(ed, t, target_db if amount_db is None else None)
    return out


def _duck_result(ed: Ed, t: Track, target: float | None) -> dict[str, Any]:
    before = bed_gap(ed, t, False)
    if before is None:
        return {}
    if target is not None and before > target + 3:
        ed.warn(f"{t.name or t.id} is {before:.0f} dB under the voice even without ducking: raise its gain by {before - target + 8:.0f} dB to have {target:g} dB under speech and more in the pauses")
    after = bed_gap(ed, t, True)
    return {"under_voice_db": {"while_speaking": after, "without_ducking": before}}


@op("audio")
def detach_audio(ed: Ed, clip: Ref, track: str | None = None, bus: str = "dialogue") -> dict[str, Any]:
    """Move the sound of video clips to its own audio track so it can be cut separately."""
    made = []
    for _, c in ed.select(clip):
        if c.kind != "video" or not c.asset or not ed.asset(c.asset).has_audio:
            raise UserError(f"{c.id} has no sound to detach")
        a = Clip(kind="audio", asset=c.asset, start=c.start, duration=c.duration, src_in=c.src_in, retime=Retime.model_validate(c.retime.model_dump()), audio=c.audio.model_copy(deep=True), name=(c.name or "") + " audio")
        a.audio.mute = False
        g = c.group or new_id("g")
        a.group = c.group = g
        c.audio.mute = True
        tr = ed.track(track) if track else next((t for t in ed.seq.tracks if t.type == "audio" and t.bus == bus and not tl.overlaps(t, a.start, a.end)), None)
        if tr is None:
            tr = tl.free_track(ed.seq, a.start, a.end, "audio", len(ed.seq.tracks))
            tr.name, tr.bus = "Dialogue", bus
        ed.put(tr, a, "error")
        made.append(a.id)
    ed.touched += made
    return {"audio_clips": made}


@op("audio")
def match_loudness(ed: Ed, clip: Ref = "all", target_lufs: float = -18) -> dict[str, Any]:
    """Bring each clip's own loudness to the same level (measured on the part that is used). The final mix is normalised separately at export."""
    from ..audio.engine import measure
    from ..audio.source import SR, load, slice_seconds

    out = {}
    for _, c in ed.select(clip):
        if c.kind not in ("video", "audio") or not c.asset or c.audio.mute:
            continue
        a = ed.asset(c.asset)
        if not (a.has_audio or a.kind == "audio"):
            continue
        lo, hi = tl.source_range(c)
        m = measure(slice_seconds(load(a, c.audio.stream), lo, int(max(0.5, hi - lo) * SR)))
        if m["lufs"] <= -55:
            continue
        g = max(-24.0, min(24.0, target_lufs - m["lufs"]))
        c.audio.gain_db = round(g, 1)
        out[c.id] = {"was_lufs": m["lufs"], "gain_db": c.audio.gain_db}
        ed.touched.append(c.id)
    if not out:
        raise UserError("None of those clips has audible sound")
    return out


@op("audio")
def replace_audio(ed: Ed, clip: Ref, asset: str, keep_original_db: float | None = None) -> dict[str, Any]:
    """Use another file for the sound of video clips (a cleaned voice, an external recorder), aligned with the picture. The original is
    muted, or kept at keep_original_db."""
    a = ed.asset(asset)
    made = []
    for _, c in ed.select(clip):
        n = Clip(kind="audio", asset=a.id, start=c.start, duration=c.duration, src_in=c.src_in, retime=Retime.model_validate(c.retime.model_dump()), audio=c.audio.model_copy(deep=True), name=a.name)
        n.audio.mute = False
        if a.duration and n.src_in + 0.05 > a.duration:
            raise UserError(f"{a.name} is too short for {c.id}: it starts at {n.src_in:.1f}s of the source")
        c.group = n.group = c.group or new_id("g")
        if keep_original_db is None:
            c.audio.mute = True
        else:
            c.audio.gain_db = keep_original_db
        tr = next((t for t in ed.seq.tracks if t.type == "audio" and t.bus == "dialogue" and not tl.overlaps(t, n.start, n.end)), None)
        if tr is None:
            tr = tl.free_track(ed.seq, n.start, n.end, "audio", len(ed.seq.tracks))
            tr.name, tr.bus = "Dialogue", "dialogue"
        ed.put(tr, n, "error")
        made.append(n.id)
    ed.touched += made
    return {"audio_clips": made}
