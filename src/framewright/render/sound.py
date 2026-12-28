"""What pictures can hear: envelopes for audio() expressions, spectrum and samples for visualisers.

One ``Hearing`` is worked out from the unmastered mix before a view or an export and handed to every renderer. Everything in it is a pure
function of time (no state from frame to frame), so a moment looks the same in the viewer, in the export and in any export worker.

A generator asks for sound in its header with "sound": {"bands": <count or param name>} (spectrum), {"envelope": <count or param>} (loudness
along time) or {"samples": <count or param>} (the wave itself). It then gets the shared parameters below and can call band(i), bandAt(x), wave(i).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft

from ..audio.engine import AudioEngine, Reactive, features
from ..audio.source import SR
from ..core import anim
from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Track

RATE = 100  # spectrum rows a second
FINE = 256  # log-spaced bands a row is kept in; any number of bars is an average of these
F0, F1 = 20.0, 20000.0
LONG, SHORT, PADDED = 4096, 1536, 16384  # a long window separates low notes, a short one keeps hits sharp
TILT = 1.5  # dB per octave on top of equal energy per octave: music falls off towards the top, and a flat picture reads better
BLOCK = 64

SOURCE = {"type": "asset", "default": None, "raw": True, "desc": 'What to show: "mix" (default), "voice", a bus such as "music", a track id or name, or a list of these'}
BANDS: dict[str, dict[str, Any]] = {
    "source": SOURCE,
    "low": {"type": "float", "default": 0, "min": 0, "max": 2000, "desc": "Lowest frequency shown (Hz); 0 = where this sound begins"},
    "high": {"type": "float", "default": 0, "min": 0, "max": 20000, "desc": "Highest frequency shown (Hz); 0 = where this sound ends"},
    "attack": {"type": "float", "default": 0.02, "min": 0, "max": 0.5, "desc": "Seconds to rise"},
    "release": {"type": "float", "default": 0.22, "min": 0.01, "max": 3, "desc": "Seconds to fall"},
    "range": {"type": "float", "default": 42, "min": 10, "max": 90, "desc": "Quietest level shown, in dB under the loudest; smaller = more contrast"},
    "boost": {"type": "float", "default": 0, "min": -30, "max": 30, "desc": "dB"},
}
WAVE: dict[str, dict[str, Any]] = {"source": SOURCE, "boost": BANDS["boost"]}
GLSL = """uniform sampler2D bandTex,waveTex;uniform int nbands,nwave;uniform float waveShift;
vec2 band(int i){return texelFetch(bandTex,ivec2(clamp(i,0,nbands-1),0),0).rg;} // level and slowly falling peak, 0..1
vec2 wave(int i){return texelFetch(waveTex,ivec2(clamp(i,0,nwave-1),0),0).rg;}
vec2 curve4(vec2 a,vec2 b,vec2 c,vec2 d,float f){float g=1.-f,f2=f*f,f3=f2*f;return (a*g*g*g+b*(3.*f3-6.*f2+4.)+c*(3.*(f+f2-f3)+1.)+d*f3)/6.;} // B-spline: calm, and never past its points
vec2 bandAt(float x){float q=clamp(x,0.,1.)*float(nbands-1);int i=int(floor(q));return curve4(band(i-1),band(i),band(i+1),band(i+2),q-float(i));} // smooth curve, x 0..1
vec2 waveAt(float x){float q=clamp(x,0.,1.)*float(nwave-1);int i=int(floor(q));return curve4(wave(i-1),wave(i),wave(i+1),wave(i+2),q-float(i));}
float segd(vec2 p,vec2 a,vec2 b){vec2 e=b-a,q=p-a;return length(q-e*clamp(dot(q,e)/max(dot(e,e),1e-6),0.,1.));} // distance to a line piece
vec4 tint(vec4 a,vec4 b,float k){k=clamp(k,0.,1.);return vec4(toSrgb(max(oklab2lin(mix(lin2oklab(toLin(a.rgb)),lin2oklab(toLin(b.rgb)),k)),0.)),mix(a.a,b.a,k));} // clean mix of two colours, straight alpha
"""


def header(meta: dict[str, Any], params: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Shared parameters and GLSL for a generator that listens."""
    s = meta["sound"]
    bad = [k for k in s if k not in ("bands", "envelope", "samples", "window")]
    if bad:
        raise ValueError(f"{meta['id']}: unknown sound input {bad[0]!r}")
    return {**(BANDS if "bands" in s else WAVE), **params}, GLSL


def inline(code: str) -> dict[str, Any]:
    """What a hand-written generator listens to, read from the functions it calls."""
    s: dict[str, Any] = {}
    p: dict[str, Any] = {}
    if re.search(r"\bband(At)?\s*\(", code):
        s["bands"] = "bars"
        p["bars"] = {"type": "int", "default": 64, "min": 1, "max": 512}
    if re.search(r"\bwave(At)?\s*\(", code):
        s |= {"samples": 512, "window": "window"}
        p["window"] = {"type": "float", "default": 0.04, "min": 0.002, "max": 2, "desc": "Seconds of sound"}
    return {"sound": s, "params": p} if s else {}


# --------------------------------------------------------------------------- one sound


@lru_cache(2)
def _window(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float32)
    return w / math.sqrt(float((w**2).sum()))


@lru_cache(1)
def _edges() -> np.ndarray:
    """Fine band edges as positions on the padded FFT's frequency axis."""
    return F0 * (F1 / F0) ** (np.arange(FINE + 1) / FINE) / (SR / PADDED)


@lru_cache(1)
def _tilt() -> np.ndarray:
    return (TILT * np.log2((F1 / F0) ** ((np.arange(FINE) + 0.5) / FINE) * F0 / 1000)).astype(np.float32)


@lru_cache(1)
def _low_share() -> np.ndarray:
    f = F0 * (F1 / F0) ** ((np.arange(FINE) + 0.5) / FINE)
    k = np.clip(np.log2(f / 300) / np.log2(900 / 300), 0, 1)
    return (1 - k * k * (3 - 2 * k)).astype(np.float32)


@lru_cache(256)
def _weights(n: int, lo: float, hi: float) -> np.ndarray:
    """(fine bands, n): how much of each fine band belongs to each bar."""
    pos = lambda f: FINE * np.log(f / F0) / np.log(F1 / F0)  # noqa: E731
    e = np.linspace(pos(lo), pos(hi), n + 1)
    j = np.arange(FINE)[:, None]
    w = np.clip(np.minimum(j + 1, e[None, 1:]) - np.maximum(j, e[None, :-1]), 0, None)
    return (w / np.maximum(w.sum(0), 1e-9)).astype(np.float32)


class Sound:
    """One source: mono samples and the levels that count as loud in it."""

    def __init__(self, x: np.ndarray, facts: list[float] | None = None):
        self.x = x  # int16, may be a file mapped into memory
        self._rows: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cells: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        if facts is None:  # in steps, so that a small edit does not move every bar of the film a hair
            ref, lo, hi = self._loud()
            facts = [float(round(ref)), lo, hi, 10 ** (round(20 * math.log10(self._loudest())) / 20)]
        self.facts = facts
        self.ref, self.lo, self.hi, self.peak = self.facts  # loud in dB, where the spectrum begins and ends in Hz, loud as a sample value

    @classmethod
    def of(cls, x: np.ndarray) -> Sound:
        mono = x.mean(1) if x.ndim == 2 else x
        top = float(np.abs(mono).max(initial=0))
        if top < 1e-4:
            return cls(np.zeros(len(mono), np.int16))
        return cls((mono * (32767 * 2.0 ** math.floor(-math.log2(top)))).astype(np.int16))  # whole doublings: an edit elsewhere leaves these samples alone

    def cut(self, a: int, n: int) -> np.ndarray:
        """Samples a..a+n as floats, silence outside."""
        out = np.zeros(n, np.float32)
        lo, hi = max(0, a), min(len(self.x), a + n)
        if hi > lo:
            out[lo - a : hi - a] = self.x[lo:hi]
        return out / 32768

    def _spectra(self, at: np.ndarray) -> np.ndarray:
        """Energy per fine band around the given sample positions."""
        out = []
        for n in (LONG, SHORT):
            fr = np.stack([self.cut(int(p) - n // 2, n) for p in at]) * _window(n)
            z = np.asarray(fft.rfft(fr, PADDED, axis=1))
            power = z.real**2 + z.imag**2
            cum = np.concatenate([np.zeros((len(at), 1), np.float32), np.cumsum(power, axis=1, dtype=np.float64)], 1)
            e = _edges() + 0.5
            i = np.clip(np.floor(e).astype(int), 0, cum.shape[1] - 2)
            c = cum[:, i] + (cum[:, i + 1] - cum[:, i]) * (e - i)
            out.append(np.maximum(np.diff(c, axis=1), 0).astype(np.float32) / PADDED)
        k = _low_share()
        return out[0] * k + out[1] * (1 - k)

    def _loud(self) -> tuple[float, float, float]:
        """The level the strongest third of an octave reaches in loud moments, and the range of notes that come near it."""
        n = len(self.x)
        if n < SR // 20 or not np.any(self.x[:: max(1, n // 200000)]):
            return 0.0, 45.0, 14000.0
        at = np.linspace(0, n - 1, min(6000, max(20, n * 20 // SR)))
        w = _weights(30, F0 * 1.5, F1 * 0.8)
        got = []
        for i in range(0, len(at), 256):
            got.append(10 * np.log10(self._spectra(at[i : i + 256]) @ w + 1e-12) + _tilt() @ w)
        db = np.concatenate(got)
        t = db.max(1)
        db, t = db[t > t.max() - 45], t[t > t.max() - 45]  # pauses say nothing about how loud loud is
        ref = float(np.percentile(t, 92))
        often = np.percentile(db, 90, axis=0) - ref
        f = F0 * 1.5 * (F1 * 0.8 / F0 / 1.5) ** (np.arange(31) / 30)
        on = np.flatnonzero(often > -24), np.flatnonzero(often > -32)
        lo, hi = (f[on[0][0]] if len(on[0]) else 45.0), (f[on[1][-1] + 1] if len(on[1]) else 14000.0)
        return ref, float(min(max(lo, 35.0), 250.0)), float(max(hi, 5000.0))

    def _loudest(self) -> float:
        n = len(self.x) // 480 * 480
        if not n:
            return 1.0
        rms = np.concatenate([np.sqrt((self.x[i : min(n, i + 4800000)].astype(np.float32).reshape(-1, 480) ** 2).mean(1)) for i in range(0, n, 4800000)]) / 32768
        rms = rms[rms > rms.max(initial=0) * 0.05]
        return max(1e-3, float(np.percentile(rms, 97))) if len(rms) else 1.0

    def rows(self, a: int, b: int) -> np.ndarray:
        """Fine band energies for rows a..b, 100 a second."""
        out = []
        for k in range(a // BLOCK, (b - 1) // BLOCK + 1):
            r = self._rows.get(k)
            if r is None:
                r = self._rows[k] = self._spectra((np.arange(BLOCK) + k * BLOCK) * (SR // RATE))
                while len(self._rows) > 48:
                    self._rows.popitem(last=False)
            out.append(r)
        s = a - a // BLOCK * BLOCK
        return np.concatenate(out)[s : s + b - a]

    def bands(self, t: float, n: int, p: dict[str, Any]) -> np.ndarray:
        """(n, 2): level and falling peak of every bar at a moment, 0..1. Rises over ``attack`` and falls over ``release`` seconds."""
        lo = min(max(F0, float(p["low"]) or self.lo), F1 / 2)
        w = _weights(n, lo, max(lo * 1.5, min(F1, float(p["high"]) or self.hi)))
        rel, att = max(0.01, float(p["release"])), max(0.0, float(p["attack"]))
        hold, fall = 0.35, 0.9  # the peak rests, then drops like something with weight
        back = math.ceil((max(rel * 4, 0.1) + hold + fall) * RATE)
        half = round(att * RATE)
        g = math.floor(t * RATE + 1e-6)
        a, b = g - back - half, g + 2 + half
        db = 10 * np.log10(self.rows(a, b) @ w + 1e-12) + _tilt() @ w - self.ref + float(p["boost"])
        v = np.clip(1 + db / max(1.0, float(p["range"])), 0, 1.15)
        v = np.where(v > 0.9, 0.9 + (1 - np.exp(-(v - 0.9) / 0.1)) * 0.1, v)  # the top bends instead of hitting a ceiling
        if half:
            k = np.bartlett(2 * half + 3)[1:-1]
            k /= k.sum()
            v = np.apply_along_axis(lambda q: np.convolve(q, k, "valid"), 0, v)
        d = math.exp(-1 / RATE / rel)
        cur = np.zeros(n)
        lv = np.empty_like(v)
        for i, row in enumerate(v):
            cur = np.maximum(row, cur * d)
            lv[i] = cur

        def at(i: int) -> np.ndarray:
            m = round((hold + fall) * RATE)
            age = np.arange(m)[::-1] / RATE
            drop = (np.maximum(0, age - hold) / fall) ** 2
            return np.stack([lv[i], (lv[i - m + 1 : i + 1] - drop[:, None]).max(0)], 1)

        f, z = min(1.0, max(0.0, t * RATE - g)), len(lv) - 1
        return at(z - 1) * (1 - f) + at(z) * f if f > 1e-4 else at(z - 1)

    def envelope(self, t0: float, span: float, n: int, boost: float) -> tuple[np.ndarray, float]:
        """(n + 3, 2) loudness (rms, peak) of cells of ``span / n`` seconds, starting one cell before t0. Cells sit on a fixed grid, so they
        travel without flicker; the second value is how much of a cell the picture has moved on."""
        cell = span / n
        first = math.floor(t0 / cell + 1e-6)
        size = max(1, round(cell * SR))
        key = (first, size, n)
        if key not in self._cells:  # a waveform of the whole film asks for the same cells in every frame
            parts = (self.cut(round((first - 1 + i) * cell * SR), size) for i in range(n + 3))
            self._cells[key] = np.array([(math.sqrt(float(np.dot(q, q)) / size), float(np.abs(q).max()) / 3) for q in parts])
            while len(self._cells) > 8:
                self._cells.popitem(last=False)
        v = self._cells[key] * (10 ** (boost / 20) / self.peak * 0.82)
        v = np.where(v > 0.7, 0.7 + 0.3 * np.tanh((v - 0.7) / 0.3), v)
        return v, float(min(1.0, max(0.0, t0 / cell - first)))

    def samples(self, t: float, span: float, n: int, boost: float) -> np.ndarray:
        """(n, 2) the wave around a moment, -1..1, held in place by starting at a rising zero crossing when there is one."""
        m = max(n, round(span * SR))
        look = min(round(0.012 * SR), m)
        c = round(t * SR)
        x = self.cut(c - m // 2 - look, m + 2 * look)
        k = max(1, m // n)
        if k > 1:
            x = np.convolve(x, np.ones(k, np.float32) / k, "same")
        slow = np.convolve(x, np.ones(96, np.float32) / 96, "same")[m // 2 : m // 2 + 2 * look]
        up = np.flatnonzero((slow[:-1] < 0) & (slow[1:] >= 0))
        s = int(up[np.argmin(np.abs(up - look))]) if len(up) else look
        y = np.interp(np.linspace(0, m - 1, n), np.arange(m), x[s : s + m]) * 10 ** (boost / 20) / (self.peak * 1.8)
        return np.stack([np.tanh(y), np.zeros(n)], 1).astype(np.float32)


@lru_cache(1)
def example() -> Sound:
    """Eight seconds of a made-up beat, for pictures in the catalogue. Never used for a project."""
    n = SR * 8
    t = np.arange(n) / SR
    r = np.random.default_rng(4)
    beat, off = t % 0.5, (t + 0.25) % 0.5
    x = 0.9 * np.sin(2 * np.pi * (50 * beat + 6 * (1 - np.exp(-beat * 30)))) * np.exp(-beat * 9)
    x += 0.25 * r.standard_normal(n) * np.exp(-((t + 0.5) % 1.0) * 22) + 0.10 * np.diff(r.standard_normal(n + 1)) * np.exp(-off * 40)
    for i, f in enumerate((110, 164.8, 220, 277.2, 329.6, 440, 659.3, 880, 1318.5, 2637)):
        x += 0.16 / (1 + i * 0.35) * np.sin(2 * np.pi * f * t + i) * (0.55 + 0.45 * np.sin(2 * np.pi * t * (0.5 + i * 0.13) + i * 2))
    return Sound.of(x.astype(np.float32))


# --------------------------------------------------------------------------- which sound


def refs_of(v: Any) -> list[str]:
    if v is None or v == "":
        return []
    out = [str(q).strip() for q in (v if isinstance(v, (list, tuple)) else str(v).split(","))]
    return [] if any(q.lower() in ("mix", "all", "master") for q in out) else out


def tracks_for(seq: Sequence, refs: list[str]) -> list[Track]:
    """Tracks with that id, name or bus. "voice" also means the sound of video clips, as in ducking, and loose audio tracks that are
    not known to be music or effects."""
    out = []
    for tr in seq.tracks:
        names = {tr.id.lower(), tr.name.lower(), (tr.bus or "").lower()}
        if tr.bus in (None, "main", "dialogue"):
            names |= {"voice", "dialogue"}
        if any(r.lower() in names for r in refs):
            out.append(tr)
    return out


def pick(seq: Sequence, root: Sequence, source: Any) -> tuple[str, Sequence, list[str]]:
    """Name, sequence and tracks of a source. The mix is what is heard at that moment, so inside a nested sequence it is the outer one's."""
    refs = refs_of(source)
    if not refs:
        return "mix", root, []
    for s in (seq, root):
        ids = sorted(t.id for t in tracks_for(s, refs))
        if ids:
            return f"{s.id}:{'+'.join(ids)}", s, ids
    raise UserError(f"No track, name or bus {', '.join(map(repr, refs))} to listen to", f"Tracks: {', '.join(f'{t.id} ({t.name})' + (f' bus {t.bus}' if t.bus else '') for t in seq.tracks)}; or \"mix\", \"voice\"")


def listens(c: Clip) -> Any:
    """The generator spec of a clip that shows sound, else None."""
    if c.kind != "generator" or not c.generator:
        return None
    if c.generator.type == "glsl":
        m = inline(c.generator.code or "")
        if not m:
            return None
        from .registry import build

        return build("generator", {"id": "glsl", **m}, c.generator.code or "")
    from .registry import registry

    s = registry().generators.get(c.generator.type)
    return s if s and s.raw.get("sound") else None


def _visuals(doc: Project, seq: Sequence, seen: tuple[str, ...] = ()) -> list[tuple[Sequence, Clip, Any]]:
    """Every clip that shows sound, in this sequence and the ones inside it."""
    out = []
    for tr in seq.tracks:
        for c in tr.clips:
            if not c.enabled or tr.type != "video":
                continue
            if c.kind == "sequence" and c.sequence and c.sequence not in seen:
                out += _visuals(doc, doc.seq(c.sequence), (*seen, seq.id))
            elif spec := listens(c):
                out.append((seq, c, spec))
    return out


def _heard(own: Sequence, root: Sequence, c: Clip, spec: Any) -> tuple[str, Sequence, list[str]]:
    from .registry import resolve_params

    assert c.generator
    try:
        return pick(own, root, resolve_params(spec, c.generator.params)["source"])
    except UserError as e:
        raise UserError(f"Clip {c.id} ({c.name or spec.id}): {e.message}", e.hint) from None


# --------------------------------------------------------------------------- everything a render needs


class Hearing(Reactive):
    """audio(band, T) for expressions, and the sounds that visualisers show."""

    def __init__(self, feats: dict[str, np.ndarray], sounds: dict[str, Sound]):
        super().__init__(feats)
        self.sounds = sounds

    def save(self, folder: Path) -> str:
        """One small file, with the samples beside it so that workers map them instead of each loading a copy."""
        names = list(self.sounds)
        for i, n in enumerate(names):
            np.save(folder / f"sound-{i}.npy", self.sounds[n].x)
        f = folder / "features.npz"
        np.savez(f, **{**self.f, "_sounds": np.array(json.dumps([[n, self.sounds[n].facts] for n in names]))})  # type: ignore[arg-type]
        return str(f)

    @classmethod
    def load(cls, path: str) -> Hearing:
        d = dict(np.load(path))
        names = json.loads(str(d.pop("_sounds", np.array("[]"))))
        return cls(d, {n: Sound(np.load(Path(path).with_name(f"sound-{i}.npy"), mmap_mode="r"), facts) for i, (n, facts) in enumerate(names)})

    def envelopes_key(self) -> str:
        return hashlib.sha1(b"".join(k.encode() + v.tobytes() for k, v in sorted(self.f.items()))).hexdigest()[:12] if self.f else ""

    def key(self, doc: Project, root: Sequence, a: float, b: float) -> str:
        """Changes when a visualiser between a and b would look different, and only then: a sound edit elsewhere re-renders nothing here."""
        h = hashlib.sha1()
        used = [(root, c, s) for tr in root.tracks if tr.type == "video" for c in tr.clips if c.enabled and c.start < b + 2 and c.end > a - 2 for s in [listens(c)] if s]
        inner = [v for tr in root.tracks for c in tr.clips if c.kind == "sequence" and c.sequence and c.start < b + 2 and c.end > a - 2 for v in _visuals(doc, doc.seq(c.sequence))]
        for seq, c, spec in used + inner:
            name, own, _ = _heard(seq, root, c, spec)
            s = self.sounds.get(name)
            if s is None:
                continue
            h.update(f"{name} {[round(q, 4) for q in s.facts]}".encode())
            assert c.generator
            p = {**spec.defaults(), **c.generator.params}
            win = spec.raw["sound"].get("window")
            reach = anim.max_abs(p.get(win, 0)) if win else 0.0
            whole = own is not root or (win is not None and "envelope" in spec.raw["sound"] and reach == 0)
            back = 1.5 + 4 * anim.max_abs(p.get("release", 0)) + anim.max_abs(p.get("attack", 0)) + reach
            lo, hi = (0, len(s.x)) if whole else (max(0, int((a - back) * SR)), max(0, int((b + 0.6 + reach) * SR)))
            h.update(s.x[lo:hi].tobytes())
        return h.hexdigest()[:16] if used or inner else ""


def _reacts(doc: Project) -> bool:
    dump = doc.model_dump_json(exclude_defaults=True)
    return "audio(" in dump or "beat_pulse" in dump or "beat_shake" in dump


def wanted(doc: Project, seq: Sequence) -> bool:
    """Something on screen follows the sound."""
    return _reacts(doc) or bool(_visuals(doc, seq))


def hear(doc: Project, seq: Sequence) -> Hearing | None:
    """Everything the picture of a sequence needs to know about its sound; None when nothing listens."""
    vis = _visuals(doc, seq)
    react = _reacts(doc)
    if not vis and not react:
        return None
    picks = {name: (s, ids) for own, c, spec in vis for name, s, ids in [_heard(own, seq, c, spec)]}
    split = {s.id for s, ids in picks.values() if ids}
    mixes: dict[str, Any] = {}

    def mix(s: Sequence) -> Any:
        if s.id not in mixes:
            mixes[s.id] = AudioEngine(doc).mix(s, master=False, stems=s.id in split)
        return mixes[s.id]

    sounds: dict[str, Sound] = {}
    for name, (s, ids) in picks.items():
        if name not in sounds:
            m = mix(s)
            parts = [m.stems[i] for i in ids if i in m.stems]
            sounds[name] = Sound.of(m.master if name == "mix" else np.sum(parts, axis=0) if parts else np.zeros(max(1, len(m.master)), np.float32))
    return Hearing(features(mix(seq).master) if react else {}, sounds)


def stamp(doc: Project, seq: Sequence) -> str:
    """Changes when the sound, or what is listened to, may have changed."""
    todo, done = [seq.id], {}
    while todo:
        s = doc.seq(todo.pop())
        if s.id in done:
            continue
        done[s.id] = [
            s.model_dump(mode="json", include={"buses"}, exclude_defaults=True),
            [[t.model_dump(mode="json", include={"id", "type", "name", "muted", "solo", "gain_db", "pan", "bus", "audio_fx", "duck"}), [c.model_dump(mode="json", include={"kind", "asset", "start", "duration", "src_in", "retime", "audio", "enabled", "sequence", "transition_in", "transition_out"}, exclude_defaults=True) for c in t.clips]] for t in s.tracks],
        ]  # fmt: skip
        todo += [c.sequence for t in s.tracks for c in t.clips if c.kind == "sequence" and c.sequence]
    want = sorted({_heard(own, seq, c, spec)[0] for own, c, spec in _visuals(doc, seq)})
    files = sorted((a.id, a.path, a.mtime) for a in doc.assets.values() if a.has_audio)
    return hashlib.sha1(json.dumps([done, want, files, _reacts(doc)], sort_keys=True, default=str).encode()).hexdigest()
