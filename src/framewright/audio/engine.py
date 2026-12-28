"""Offline audio mix: clips -> tracks -> buses -> master, sample-accurate at 48 kHz."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pedalboard

from ..core.anim import EvalCtx, is_animated
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Track
from ..core.retime import is_plain, source_span, source_time
from ..core.timecode import to_frame
from ..core.transcript import timeline_words
from . import registry as reg
from .source import SR, as_float, load, slice_seconds


def db(x: float | np.ndarray) -> Any:
    return np.power(10.0, np.asarray(x) / 20.0)


@dataclass
class Mix:
    master: np.ndarray
    stems: dict[str, np.ndarray] = field(default_factory=dict)  # track id -> audio before the master
    buses: dict[str, np.ndarray] = field(default_factory=dict)  # bus -> audio with its own processing, before the master
    gain_db: float = 0.0
    lufs: float | None = None
    warnings: list[str] = field(default_factory=list)


_clip_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_cache_bytes = 0
_lock = threading.Lock()
CACHE_LIMIT = 1_500_000_000


def _cached(key: str, make: Any) -> np.ndarray:
    global _cache_bytes
    with _lock:
        if key in _clip_cache:
            _clip_cache.move_to_end(key)
            return _clip_cache[key]
    v = make()
    with _lock:
        _clip_cache[key] = v
        _cache_bytes += v.nbytes
        while _cache_bytes > CACHE_LIMIT and len(_clip_cache) > 1:
            _, old = _clip_cache.popitem(last=False)
            _cache_bytes -= old.nbytes
    return v


def fade_curve(kind: str, x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    if kind == "linear":
        return x
    if kind == "exp":
        return x * x
    if kind == "log":
        return np.sqrt(x)
    if kind == "s":
        return x * x * (3 - 2 * x)
    return np.sin(x * np.pi / 2)


class AudioEngine:
    def __init__(self, doc: Project):
        self.doc = doc
        self.warnings: list[str] = []

    # ---- clips

    def edges(self, seq: Sequence, tr: Track, c: Clip) -> tuple[float, float, float, float]:
        """Timeline start and end of the clip's audio, and crossfade lengths at each side."""
        a, b = c.start - c.audio.lead, c.end + c.audio.tail
        fi = fo = 0.0
        one = 1.0 / seq.fps
        prev = next((q for q in tr.clips if q.enabled and q is not c and abs(q.end - c.start) < one), None)
        nxt = next((q for q in tr.clips if q.enabled and q is not c and abs(q.start - c.end) < one), None)
        t = c.transition_in
        if t and t.audio:
            if prev:
                a = min(a, c.start - t.duration * t.align)
            fi = t.duration
        if nxt and nxt.transition_in and nxt.transition_in.audio:
            t = nxt.transition_in
            b = max(b, c.end + t.duration * (1 - t.align))
            fo = t.duration
        elif c.transition_out and c.transition_out.audio:
            fo = c.transition_out.duration
        return max(0.0, a) if a < 0 else a, b, fi, fo

    def clip_audio(self, seq: Sequence, tr: Track, c: Clip) -> tuple[float, np.ndarray] | None:
        """(timeline start, processed stereo audio)"""
        ap = c.audio
        if ap.mute or not c.enabled:
            return None
        if c.kind == "sequence":
            sub = self.doc.seq(c.sequence)
            if not any(t.clips for t in sub.tracks):
                return None
        elif c.asset is None or c.kind not in ("video", "audio"):
            return None
        else:
            asset = self.doc.asset(c.asset)
            if not (asset.has_audio or asset.kind == "audio"):
                return None
        a, b, fi, fo = self.edges(seq, tr, c)
        n = int(round((b - a) * SR))
        if n <= 0 or c.retime.freeze is not None:
            return None
        t0 = a - c.start  # clip-local time of the first sample
        key = hashlib.sha1(
            json.dumps([c.model_dump(mode="json", include={"asset", "sequence", "src_in", "retime", "duration", "audio", "kind"}, exclude_defaults=True), t0, n, fi, fo, self._src_stamp(c)], sort_keys=True).encode()
        ).hexdigest()
        reactive = "audio(" in json.dumps(c.audio.model_dump(mode="json", exclude_defaults=True))
        make = lambda: self._render_clip(seq, c, t0, n, fi, fo)  # noqa: E731
        return a, (make() if reactive else _cached(key, make))

    def _src_stamp(self, c: Clip) -> Any:
        if c.kind == "sequence":
            return self.doc.seq(c.sequence).model_dump_json(exclude_defaults=True)
        a = self.doc.asset(c.asset or "")
        return [a.path, a.mtime]

    def _render_clip(self, seq: Sequence, c: Clip, t0: float, n: int, fi: float, fo: float) -> np.ndarray:
        ap = c.audio
        ctx = EvalCtx(t=0, dur=c.duration, T=c.start, fps=seq.fps)
        if c.kind == "sequence":
            sub = self.doc.seq(c.sequence)
            m = AudioEngine(self.doc)
            src: np.ndarray = m.mix(sub, master=False).master
            src_dur = len(src) / SR
        else:
            asset = self.doc.asset(c.asset or "")
            src = load(asset, ap.stream)
            src_dur = len(src) / SR
        if len(src) == 0:
            return np.zeros((n, 2), np.float32)
        x = self._retimed(c, src, src_dur, t0, n)
        if ap.channel != "stereo":
            if ap.channel in ("left", "right"):
                x = np.repeat(x[:, [0 if ap.channel == "left" else 1]], 2, 1)
            elif ap.channel == "mono":
                x = np.repeat(x.mean(1, keepdims=True), 2, 1)
            else:
                x = x[:, ::-1].copy()
        if ap.fx:
            x = reg.apply_chain(x, SR, ap.fx, ctx, t0)
        x = self._gain_pan(x, ap.gain_db, ap.pan, ctx, t0)
        # Fades: user fades run inside the clip, crossfades over the handle.
        t = t0 + np.arange(n, dtype=np.float64) / SR
        g = np.ones(n, np.float32)
        if ap.fade_in > 0:
            g *= fade_curve(ap.fade_curve, (t - t0) / ap.fade_in).astype(np.float32)
        if ap.fade_out > 0:
            g *= fade_curve(ap.fade_curve, (t[-1] - t) / ap.fade_out).astype(np.float32)
        if fi > 0:
            g *= fade_curve("equal_power", (t - t0) / fi).astype(np.float32)
        if fo > 0:
            g *= fade_curve("equal_power", (t[-1] - t) / fo).astype(np.float32)
        edge = min(int(0.003 * SR), n // 2)  # 3 ms ramps so cuts never click
        if edge > 1:
            r = np.linspace(0, 1, edge, dtype=np.float32)
            if fi == 0 and ap.fade_in == 0:
                g[:edge] *= r
            if fo == 0 and ap.fade_out == 0:
                g[-edge:] *= r[::-1]
        return x * g[:, None]

    def _retimed(self, c: Clip, src: np.ndarray, src_dur: float, t0: float, n: int) -> np.ndarray:
        r, ap = c.retime, c.audio
        pitch = 0.0 if is_animated(ap.pitch) else float(ap.pitch or 0)
        moving_pitch = is_animated(ap.pitch)
        if is_plain(r):
            x = slice_seconds(src, c.src_in + t0, n)
            if pitch or moving_pitch:
                sh = reg.envelope(ap.pitch, n, SR, EvalCtx(dur=c.duration), t0).astype(np.float64) if moving_pitch else pitch
                x = _stretch(x, 1.0, sh, n)
            return x
        simple = r.remap is None and not r.ramp and not r.loop
        if simple and ap.keep_pitch and 0.05 <= r.speed <= 20:
            span = source_span(c)
            k = r.speed
            m = int(math.ceil(n * k)) + 2
            if r.reverse:
                end = c.src_in + span - t0 * k
                x = slice_seconds(src, end - m / SR, m)[::-1].copy()
            else:
                x = slice_seconds(src, c.src_in + t0 * k, m)
            if abs(k - 1) < 1e-6 and not pitch:
                return x[:n]
            return _stretch(x, k, pitch, n)
        # Variable speed: sample the time map at control rate
        step = 256
        grid = np.arange(0, n + step, step)
        pos = np.array([source_time(c, t0 + g / SR, src_dur, 0.0) for g in grid])
        if ap.keep_pitch and not r.reverse and r.remap is None and not r.loop:
            a, b = pos[0], pos[-1]
            m = max(1, int((b - a) * SR))
            seg = slice_seconds(src, a, m)
            speed = np.maximum(0.02, np.gradient(pos) / (step / SR))
            fac = np.interp(np.linspace(a, b, m), pos + np.arange(len(pos)) * 1e-12, speed)
            fac = np.clip(fac, 0.05, 20)
            hold = 1024
            fac = np.repeat(fac[::hold], hold)[:m]
            fac = np.pad(fac, (0, m - len(fac)), mode="edge")
            return _stretch(seg, fac.astype(np.float64), pitch, n)
        p = np.interp(np.arange(n), grid, pos) * SR
        i = np.floor(p).astype(np.int64)
        f = (p - i).astype(np.float32)[:, None]
        lo, hi = max(0, int(i.min()) - 1), min(len(src), int(i.max()) + 3)
        if hi - lo < 4:
            return np.zeros((n, 2), np.float32)
        buf = as_float(src[lo:hi])
        i = np.clip(i - lo, 1, len(buf) - 3)
        a0, a1, a2, a3 = buf[i - 1], buf[i], buf[i + 1], buf[i + 2]  # cubic interpolation
        y = a1 + 0.5 * f * (a2 - a0 + f * (2 * a0 - 5 * a1 + 4 * a2 - a3 + f * (3 * (a1 - a2) + a3 - a0)))
        moving = np.abs(np.gradient(p)) > 1e-4
        y *= moving[:, None]
        return y.astype(np.float32)

    @staticmethod
    def _gain_pan(x: np.ndarray, gain: Any, pan: Any, ctx: EvalCtx, t0: float) -> np.ndarray:
        n = len(x)
        if is_animated(gain):
            g = db(reg.envelope(gain, n, SR, ctx, t0)).astype(np.float32)
            x = x * g[:, None]
        elif gain:
            x = x * np.float32(db(float(gain)))
        if is_animated(pan) or pan:
            p = reg.envelope(pan, n, SR, ctx, t0) if is_animated(pan) else np.full(n, float(pan), np.float32)
            p = np.clip(p, -1, 1)
            # Balance law: the far side fades, the near side keeps its level.
            x = x * np.stack([np.minimum(1, 1 - p), np.minimum(1, 1 + p)], 1)
        return x

    # ---- tracks

    def _audible(self, seq: Sequence) -> list[Track]:
        solo = any(t.solo for t in seq.tracks)
        return [t for t in seq.tracks if not t.muted and (t.solo or not solo)]

    def track_audio(self, seq: Sequence, tr: Track, n: int) -> np.ndarray | None:
        parts = [p for c in tr.clips for p in [self.clip_audio(seq, tr, c)] if p is not None]
        if not parts:
            return None
        out = np.zeros((n, 2), np.float32)
        for start, x in parts:
            i = int(round(start * SR))
            lo, hi = max(0, i), min(n, i + len(x))
            if hi > lo:
                out[lo:hi] += x[lo - i : hi - i]
        ctx = EvalCtx(dur=n / SR, fps=seq.fps)
        if tr.audio_fx:
            out = reg.apply_chain(out, SR, tr.audio_fx, ctx)
        return self._gain_pan(out, tr.gain_db, tr.pan, ctx, 0.0)

    def mix(self, seq: Sequence, master: bool = True, stems: bool = False, only: list[str] | None = None, surround: bool = False) -> Mix:
        """The finished sound: stereo, or six channels (FL FR FC LFE BL BR) with surround."""
        dur = seq.end()
        n = int(round(to_frame(dur, seq.fps) / seq.fps * SR))
        res = Mix(np.zeros((max(n, 1), 6 if surround else 2), np.float32))
        if n <= 0:
            return res
        tracks: dict[str, np.ndarray] = {}
        for tr in self._audible(seq):
            if only is not None and tr.id not in only:
                continue
            x = self.track_audio(seq, tr, n)
            if x is not None:
                tracks[tr.id] = x
        by_id = {t.id: t for t in seq.tracks}
        spoken: list[tuple[float, float]] | None = None
        for tid in list(tracks):
            d = by_id[tid].duck
            if d:
                fixed = {b.name: float(b.gain_db) for b in seq.buses if not is_animated(b.gain_db)}
                away = fixed.get("dialogue", 0.0) - fixed.get(by_id[tid].bus or "", 0.0)
                if spoken is None and d.get("target_db") is not None:
                    spoken = [(w.t0, w.t1) for w in timeline_words(self.doc, seq)]
                tracks[tid] = self._duck(tracks[tid], d, tracks, by_id, tid, away, spoken)
        from .surround import BY_BUS, place, spec_for

        buses: dict[Any, np.ndarray] = {}
        where: dict[Any, Any] = {}
        defs = {b.name: b for b in seq.buses}
        ctx = EvalCtx(dur=dur, fps=seq.fps)
        for tid, x in tracks.items():
            name: Any = by_id[tid].bus or "main"
            if surround:  # tracks of one bus that sit in different places are treated one by one
                spec = spec_for(by_id[tid])
                name = (name, json.dumps(spec, sort_keys=True))
                where[name] = spec
            if name in buses:
                buses[name] += x
            else:
                buses[name] = x.copy()
            for to, level in by_id[tid].sends.items():
                key: Any = to
                if surround:
                    spec = BY_BUS.get(to, "ambience")
                    key = (to, json.dumps(spec))
                    where[key] = spec
                y = self._gain_pan(x, level, 0, ctx, 0)
                buses[key] = buses[key] + y if key in buses else y.copy()
        out = res.master
        for name, x in buses.items():
            b = defs.get(name[0] if surround else name)
            if b:
                if b.mute:
                    continue
                if b.fx:
                    x = reg.apply_chain(x, SR, b.fx, ctx)
                x = self._gain_pan(x, b.gain_db, 0, ctx, 0)
            if stems and not surround:
                res.buses[name] = x
            out += place(x, where[name], ctx) if surround else x
        if stems:
            res.stems = tracks
        if master:
            if seq.master_fx:
                out = np.concatenate([reg.apply_chain(np.ascontiguousarray(out[:, i : i + 2]), SR, seq.master_fx, ctx) for i in range(0, out.shape[1], 2)], 1)
            out = self._gain_pan(out, seq.master_gain_db, 0, ctx, 0)
            if seq.loudness is not None:
                out, res.gain_db, res.lufs = normalise(out, seq.loudness, seq.true_peak)
            elif np.abs(out).max(initial=0) > 1:
                out = limit(out, seq.true_peak)
        res.master = out
        res.warnings = self.warnings
        return res

    def _duck(self, x: np.ndarray, d: dict[str, Any], tracks: dict[str, np.ndarray], by_id: dict[str, Track], me: str, offset: float = 0.0, spoken: list[tuple[float, float]] | None = None) -> np.ndarray:
        """offset: how much further apart the two end up through the fixed gains of their buses. spoken: when somebody talks, from transcripts."""
        under = d.get("under") or ["dialogue"]
        keys = [y for tid, y in tracks.items() if tid != me and (tid in under or by_id[tid].name in under or by_id[tid].bus in under or ("dialogue" in under and by_id[tid].type == "video" and by_id[tid].bus is None))]
        if not keys:
            known = ", ".join(f"{t.id} ({t.name})" for t in by_id.values())
            raise_if = [u for u in under if u != "dialogue" and not any(u in (t.id, t.name, t.bus) for t in by_id.values())]
            if raise_if:
                raise UserError(f"Ducking on {me}: no track or bus called {raise_if[0]!r}", f"Tracks: {known}")
            return x
        voice = np.sum(keys, axis=0)
        key = voice.mean(1)
        thr = float(d.get("threshold_db", -38))
        att, rel, hold = float(d.get("attack", 0.12)), float(d.get("release", 0.5)), float(d.get("hold", 0.35))
        hop = 480
        m = len(key) // hop + 1
        pad = np.pad(key, (0, m * hop - len(key)))
        env = 20 * np.log10(np.sqrt((pad.reshape(m, hop) ** 2).mean(1)) + 1e-9)
        loud = env[env > -70]
        if len(loud) and (top := float(np.percentile(loud, 90))) > -42:
            thr = min(thr, top - 14)  # a quiet recording of a voice still counts, the hum of a quiet street does not
        active = env > thr
        h = int(hold * SR / hop)
        la = int(att * SR / hop)  # start before the voice does
        idx = np.flatnonzero(active)
        mask = np.zeros(m + 1, np.int32)
        for i in idx:
            mask[max(0, i - la)] += 1
            mask[min(m, i + h + 1)] -= 1
        on = np.cumsum(mask[:-1]) > 0
        amount = -abs(float(d.get("amount_db") or 12))
        if d.get("target_db") is not None:
            talk = np.repeat(active, hop)
            if spoken:
                talk = np.zeros(len(x), bool)
                for a, b in spoken:
                    talk[int(max(0.0, a) * SR) : int(max(0.0, b) * SR)] = True
            # sound of footage that nobody transcribed may be traffic or wind: step back from it, but never bury the music under it
            sure = bool(spoken) or any(by_id[tid].bus == "dialogue" for tid in tracks if tid != me)
            amount = -duck_depth(x, voice, talk, float(d["target_db"]) - offset, 30 if sure else 10)
        g = np.zeros(m)
        cur = 0.0
        ka, kr = 1 - math.exp(-hop / SR / max(0.01, att / 2.5)), 1 - math.exp(-hop / SR / max(0.01, rel / 2.5))
        for i in range(m):
            tgt = amount if on[i] else 0.0
            cur += (tgt - cur) * (ka if tgt < cur else kr)
            g[i] = cur
        gain = db(np.interp(np.arange(len(x)) / hop, np.arange(m) + 0.5, g)).astype(np.float32)
        return x * gain[:, None]


def _level(x: np.ndarray, on: np.ndarray) -> float:
    return 10 * math.log10(float((x[on].astype(np.float64) ** 2).mean()) + 1e-12)


def duck_depth(x: np.ndarray, voice: np.ndarray, talk: np.ndarray, target: float, most: float) -> float:
    """dB to take off ``x`` so that it ends ``target`` dB under the voice while somebody talks; 0 when it is that quiet already."""
    n = min(len(talk), len(x), len(voice))
    on = talk[:n]
    if not on.any() or (bed := _level(x[:n], on)) < -90:
        return 0.0
    return float(np.clip(target - (_level(voice[:n], on) - bed), 0, most))


def voice_over_music(m: Mix, spoken: list[tuple[float, float]] | None, bed: np.ndarray | None = None) -> float | None:
    """How many dB the voice is above the music (or ``bed``) while somebody speaks, measured on the finished buses.
    spoken: when, from the transcripts; None = wherever the other tracks are clearly audible."""
    bed = m.buses.get("music") if bed is None else bed
    talk = [x for b, x in m.buses.items() if b not in ("music", "sfx", "ambience") and x is not bed]
    on = np.zeros(len(m.master), bool)
    for a, b in spoken or []:
        on[int(max(0.0, a) * SR) : int(max(0.0, b) * SR)] = True
    if spoken is None and talk:
        v = np.sum(talk, axis=0)
        hop = 480
        env = 10 * np.log10((v[: len(v) // hop * hop].reshape(-1, hop * v.shape[1]).astype(np.float64) ** 2).mean(1) + 1e-12)
        if len(env) and env.max() > -60:
            on[: len(env) * hop] = np.repeat(env > max(-58, np.percentile(env[env > -70], 90) - 20), hop)
    if bed is None or not talk or not on.any():
        return None
    under = _level(bed, on)
    return None if under < -90 else round(_level(np.sum(talk, axis=0), on) - under, 1)


def _stretch(x: np.ndarray, speed: float | np.ndarray, pitch: float | np.ndarray, n: int) -> np.ndarray:
    if isinstance(pitch, np.ndarray):  # the stretcher applies a moving pitch about 74 ms early (measured)
        lag = min(len(pitch) - 1, int(0.0737 * SR))
        pitch = np.concatenate([np.full(lag, pitch[0], pitch.dtype), pitch[: len(pitch) - lag]])
    y = pedalboard.time_stretch(np.ascontiguousarray(x.T, np.float32), SR, stretch_factor=speed, pitch_shift_in_semitones=pitch, high_quality=True).T
    if len(y) < n:
        y = np.pad(y, ((0, n - len(y)), (0, 0)))
    return np.asarray(y[:n], np.float32)


# --------------------------------------------------------------------------- loudness


def measure(x: np.ndarray) -> dict[str, float]:
    """Integrated loudness, loudness range, true peak, sample peak and RMS."""
    import pyloudnorm as pyln

    out = {"lufs": -70.0, "peak_db": -120.0, "true_peak_db": -120.0, "rms_db": -120.0, "lra": 0.0}
    if len(x) < SR * 0.4 or not np.any(x):
        return out
    meter = pyln.Meter(SR)
    if x.ndim == 2 and x.shape[1] == 6:
        from .surround import FIVE

        heard = x[:, FIVE]
    else:
        heard = x
    out["lufs"] = float(max(-70.0, meter.integrated_loudness(heard.astype(np.float64))))
    pk = float(np.abs(x).max())
    out["peak_db"] = 20 * math.log10(pk + 1e-9)
    out["true_peak_db"] = 20 * math.log10(true_peak(x) + 1e-9)
    out["rms_db"] = 20 * math.log10(float(np.sqrt((x.astype(np.float64) ** 2).mean())) + 1e-9)
    if len(x) > SR * 6:
        st = [meter.integrated_loudness(heard[i : i + 3 * SR].astype(np.float64)) for i in range(0, len(x) - 3 * SR, max(SR, len(x) // 60))]
        st = [s for s in st if s > -50]
        if len(st) > 3:
            out["lra"] = float(np.percentile(st, 95) - np.percentile(st, 10))
    return {k: round(v, 2) for k, v in out.items()}


def true_peak(x: np.ndarray) -> float:
    from scipy.signal import resample_poly

    pk = float(np.abs(x).max(initial=0))
    if pk < 0.25:
        return pk
    best = pk
    blk = SR * 10
    for i in range(0, len(x), blk):
        seg = x[max(0, i - 64) : i + blk + 64]
        if np.abs(seg).max(initial=0) > best * 0.7:
            best = max(best, float(np.abs(resample_poly(seg, 4, 1, axis=0)).max(initial=0)))
    return best


def limit(x: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """Transparent look-ahead true-peak limiter."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly

    ceil = float(db(ceiling_db - 0.1))
    n = len(x)
    pk = np.abs(x).max(1)
    hot = np.flatnonzero(pk > ceil * 0.7)
    if len(hot) == 0:
        return x
    up = np.zeros(n, np.float32)
    blk = SR * 20
    for i in range(0, n, blk):
        a, b = max(0, i - 64), min(n, i + blk + 64)
        o = np.abs(resample_poly(x[a:b], 4, 1, axis=0)).max(1)[: (b - a) * 4].reshape(-1, 4).max(1)
        up[i : min(n, i + blk)] = o[i - a : i - a + min(blk, n - i)]
    pk = np.maximum(pk, up)
    if pk.max() <= ceil:
        return x
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    look = int(0.005 * SR)
    g = -maximum_filter1d(-need, look * 2 + 1)
    # slow release: smooth the reduction with a longer window, never above what is needed
    rel = int(0.06 * SR)
    red = maximum_filter1d(1 - g, rel) * 0.5 + (1 - g) * 0.5
    g = 1 - np.maximum(red, 1 - g)
    g = uniform_filter1d(uniform_filter1d(g, look), look)
    g = np.minimum(g, 1.0)
    y = x * g[:, None].astype(np.float32)
    return np.clip(y, -ceil * 1.001, ceil * 1.001).astype(np.float32)


def normalise(x: np.ndarray, target: float, ceiling: float) -> tuple[np.ndarray, float, float]:
    """Bring the mix to a loudness target, limiting only what would exceed the ceiling."""
    m = measure(x)
    if m["lufs"] <= -60:
        return x, 0.0, m["lufs"]
    gain = target - m["lufs"]
    y = x * np.float32(db(gain))
    y = limit(y, ceiling)
    after = measure(y)["lufs"]
    if abs(after - target) > 0.4:  # limiting cost some loudness: one correction pass
        extra = min(3.0, target - after)
        y = limit(y * np.float32(db(extra)), ceiling)
        gain += extra
        after = measure(y)["lufs"]
    return y, gain, after


# --------------------------------------------------------------------------- features for audio-reactive expressions

FEATURE_FPS = 100
BANDS = {"sub": (20, 60), "bass": (40, 160), "lowmid": (160, 500), "mid": (500, 2000), "high": (2000, 6000), "treble": (6000, 16000)}


def features(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-band envelopes in 0..1 at 100 Hz, plus 'level' and 'beat' (onset strength)."""
    mono = x.mean(1) if x.ndim == 2 else x
    hop = SR // FEATURE_FPS
    m = max(1, len(mono) // hop)
    win = 2048
    w = np.hanning(win).astype(np.float32)
    pad = np.pad(mono.astype(np.float32), (win // 2, win))
    freqs = np.fft.rfftfreq(win, 1 / SR)
    sel = {b: (freqs >= lo) & (freqs < hi) for b, (lo, hi) in BANDS.items()}
    out = {b: np.zeros(m, np.float32) for b in BANDS}
    flux = np.zeros(m, np.float32)
    prev = None
    for i in range(0, m, 512):
        k = min(512, m - i)
        fr = np.stack([pad[(i + j) * hop : (i + j) * hop + win] * w for j in range(k)])
        mag = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
        for b, s in sel.items():
            out[b][i : i + k] = np.sqrt((mag[:, s] ** 2).mean(1))
        lg = np.log1p(mag)
        d = np.diff(lg, axis=0, prepend=lg[:1] if prev is None else prev)
        flux[i : i + k] = np.maximum(d, 0).mean(1)
        prev = lg[-1:]
    rms = np.sqrt(np.convolve(mono.astype(np.float64) ** 2, np.ones(hop) / hop, "same")[hop // 2 :: hop][:m]).astype(np.float32)
    out["level"] = np.pad(rms, (0, m - len(rms)))
    for k2, v in out.items():
        r = float(np.percentile(v, 98)) or 1.0
        e = np.clip(v / r, 0, 1)
        # fast attack, slower release reads well on screen
        cur = 0.0
        for i, q in enumerate(e):
            cur = q if q > cur else cur + (q - cur) * 0.18
            e[i] = cur
        out[k2] = e
    r = float(np.percentile(flux, 99)) or 1.0
    f = np.clip(flux / r, 0, 1) ** 2
    cur = 0.0
    for i, q in enumerate(f):
        cur = q if q > cur else cur * 0.86
        f[i] = cur
    out["beat"] = f
    return out


class Reactive:
    """audio(band, T) lookups for expressions."""

    def __init__(self, feats: dict[str, np.ndarray]):
        self.f = feats

    def __call__(self, band: str, t: float) -> float:
        a = self.f.get(band)
        if a is None:
            raise UserError(f"audio({band!r}): unknown band", f"Bands: {', '.join(self.f)}")
        i = t * FEATURE_FPS
        if i < 0 or i >= len(a) - 1:
            return 0.0
        j = int(i)
        return float(a[j] + (a[j + 1] - a[j]) * (i - j))
