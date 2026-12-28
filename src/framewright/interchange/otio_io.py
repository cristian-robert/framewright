"""OpenTimelineIO (.otio): written and read as plain JSON, so nothing needs installing.

Every object also carries its Framewright settings under metadata["framewright"], which makes a round trip lossless. When another
program has moved or trimmed a clip, its timing wins and the settings stay.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .. import __version__
from ..core.errors import UserError
from ..core.model import Asset, Clip, Marker, Project, Sequence, Track, Transition, explain, new_id
from ..core.retime import is_plain
from ..core.timeline import shift_keys
from . import dispatch as dx
from .dispatch import Can, Cut, Draft, Grid, Lost

KEY = "framewright"
CAN = Can("OTIO", frozenset({"video", "image", "audio", "sequence", "null"}), frozenset())
COLORS = {"RED": "#FF3B30", "ORANGE": "#FF9F0A", "YELLOW": "#FFD60A", "GREEN": "#34C759", "CYAN": "#64D2FF", "BLUE": "#0A84FF", "PURPLE": "#BF5AF2", "PINK": "#FF375F", "MAGENTA": "#FF00FF", "BLACK": "#000000", "WHITE": "#FFFFFF"}

J = dict[str, Any]


def num(r: Fraction) -> float:
    return float(r) if r.denominator != 1 else float(r.numerator)


def time(value: float, rate: Fraction) -> J:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": num(rate), "value": float(value)}


def span(start: float, length: float, rate: Fraction, start_rate: Fraction | None = None) -> J:
    return {"OTIO_SCHEMA": "TimeRange.1", "start_time": time(start, start_rate or rate), "duration": time(length, rate)}


def dump(o: Any, **kw: Any) -> J:
    return o.model_dump(mode="json", exclude_defaults=True, **kw)


# --------------------------------------------------------------------------- writing


class Writer:
    def __init__(self, doc: Project, lost: Lost, warnings: list[str]):
        self.doc, self.lost, self.warnings = doc, lost, warnings
        self.busy: list[str] = []
        self.motion: set[str] = set()

    def reference(self, a: Asset, g: Grid) -> J:
        m = dx.media_of(a)
        r = m.rate or g.rate
        still = a.kind == "image"
        p = Path(a.path)
        if not p.exists():
            self.warnings.append(f"{a.name}: file not found at {a.path}")
        return {
            "OTIO_SCHEMA": "ExternalReference.1", "name": a.name, "target_url": p.as_uri() if p.is_absolute() else a.path,
            "available_range": None if still else span(round(m.start * r), round(m.duration * r), r),
            "available_image_bounds": None, "metadata": {KEY: {"asset": dump(a)}},
        }  # fmt: skip

    def markers(self, seq: Sequence, g: Grid) -> list[J]:
        out = []
        for m in sorted(seq.markers, key=lambda m: m.t):
            near = min(COLORS, key=lambda k: _far(COLORS[k], m.color))
            out.append({"OTIO_SCHEMA": "Marker.2", "name": m.name, "color": near, "comment": m.note, "marked_range": span(g.f(m.t), g.f(m.duration), g.rate), "metadata": {KEY: dump(m)}})
        return out

    def item(self, seq: Sequence, tr: Track, q: Cut, g: Grid) -> J:
        c = q.clip
        meta: J = {KEY: {"clip": dump(c), "frames": [q.f0, q.f1]}}
        for m in [x.track for x in c.masks if x.track] + ([c.follow["track"]] if c.follow and c.follow.get("track") else []):
            self.motion.add(m)
        effects: list[J] = []
        rate, start = g.rate, 0
        if c.kind in ("video", "audio") and c.asset:
            media = dx.media_of(self.doc.asset(c.asset))
            rate = media.rate or g.rate
            src = c.retime.freeze if c.retime.freeze is not None else c.src_in
            start = round(media.start * rate) + dx.first_frame(src, float(rate))
        elif c.kind == "sequence":
            rate = dx.rate_of(self.doc.seq(c.sequence).fps)
            start = dx.first_frame(c.src_in, float(rate))
        r = c.retime
        if r.freeze is not None:
            effects.append({"OTIO_SCHEMA": "FreezeFrame.1", "name": "", "effect_name": "FreezeFrame", "time_scalar": 0.0, "enabled": True, "metadata": {}})
        elif not is_plain(r) and c.kind in ("video", "audio", "sequence"):
            pts = dx.time_map(c, g.fps)
            scale = (pts[-1][1] - pts[0][1]) / max(1e-9, c.duration)
            if len(pts) > 2:
                self.lost.add("speed ramps for other programs (they see the average speed; Framewright reads the exact ramp back)", c.id)
            effects.append({"OTIO_SCHEMA": "LinearTimeWarp.1", "name": "", "effect_name": "LinearTimeWarp", "time_scalar": round(scale, 6), "enabled": True, "metadata": {}})
        for what in dx.leftovers(CAN, tr, c).values():
            self.lost.add(f"{what} (kept for Framewright, other programs ignore it)", c.id)
        rng = span(start, q.n, g.rate, rate)
        base = {"name": dx.clip_name(self.doc, c), "source_range": rng, "effects": effects, "markers": [], "enabled": c.enabled, "color": None, "metadata": meta}
        if c.kind == "sequence":
            return {**self.stack(self.doc.seq(c.sequence)), **base}
        ref: J = {"OTIO_SCHEMA": "MissingReference.1", "name": "", "available_range": None, "available_image_bounds": None, "metadata": {}}
        if c.asset:
            ref = self.reference(self.doc.asset(c.asset), g)
        elif c.kind != "null":
            ref = {"OTIO_SCHEMA": "GeneratorReference.1", "name": c.kind, "generator_kind": c.kind, "parameters": {"text": c.text.text} if c.text else {}, "available_range": None, "available_image_bounds": None, "metadata": {}}
        return {"OTIO_SCHEMA": "Clip.1", **base, "media_reference": ref}  # the older schema: every version of the library reads it

    def track(self, seq: Sequence, tr: Track, g: Grid) -> J:
        kids: list[J] = []
        at = 0
        for q in dx.lay_out(seq, tr):
            if q.f0 > at:
                kids.append({"OTIO_SCHEMA": "Gap.1", "name": "", "source_range": span(0, q.f0 - at, g.rate), "effects": [], "markers": [], "enabled": True, "metadata": {}})
            if m := q.head:
                kids.append(self.transition(m.cut - m.f0, m.f1 - m.cut, m.spec, g, q.clip.id))
            kids.append(self.item(seq, tr, q, g))
            if (m := q.tail) and not m.b:
                kids.append(self.transition(m.f1 - m.f0, 0, m.spec, g, q.clip.id))
            at = q.f1
        on = not tr.muted if tr.type == "audio" else not tr.hidden
        return {"OTIO_SCHEMA": "Track.1", "name": tr.name or tr.id, "kind": "Audio" if tr.type == "audio" else "Video", "source_range": None, "effects": [], "markers": [], "enabled": on, "color": None, "children": kids, "metadata": {KEY: {"track": dump(tr, exclude={"clips"}) | {"id": tr.id}}}}

    def transition(self, before: int, after: int, t: Transition, g: Grid, cid: str) -> J:
        known = t.type in dx.DISSOLVES
        if not known:
            self.lost.add(f"transition {t.type} (kept for Framewright, other programs see a custom transition)", cid)
        return {"OTIO_SCHEMA": "Transition.1", "name": t.type, "transition_type": "SMPTE_Dissolve" if known else "Custom_Transition", "in_offset": time(before, g.rate), "out_offset": time(after, g.rate), "metadata": {KEY: dump(t)}}

    def stack(self, seq: Sequence) -> J:
        if seq.id in self.busy:
            raise UserError("Sequences are nested in a loop")
        self.busy.append(seq.id)
        g = Grid(seq.fps)
        dx.report_sequence(self.lost, seq)
        kids = [self.track(seq, t, g) for t in seq.tracks]
        self.busy.pop()
        meta = dump(seq, exclude={"tracks", "markers"}) | {"id": seq.id, "name": seq.name, "width": seq.width, "height": seq.height, "fps": seq.fps, "loudness": seq.loudness}
        return {"OTIO_SCHEMA": "Stack.1", "name": seq.name, "source_range": None, "effects": [], "markers": self.markers(seq, g), "enabled": True, "color": None, "children": kids, "metadata": {KEY: {"sequence": meta}}}


def _far(a: str, b: str) -> float:
    from ..core.color import parse_color

    return sum((x - y) ** 2 for x, y in zip(parse_color(a)[:3], parse_color(b)[:3]))


def write(doc: Project, seq: Sequence, path: Path, lost: Lost, warnings: list[str], options: dict[str, Any]) -> dict[str, Any]:
    w = Writer(doc, lost, warnings)
    tracks = w.stack(seq)
    # Assets used only inside settings (mattes, textures, masks) travel in the metadata.
    used, text = set(), json.dumps(tracks)
    for a in doc.assets.values():
        if f'"{a.id}"' in text:
            used.add(a.id)
    meta = {"version": __version__, "assets": {i: dump(doc.assets[i]) | {"id": i} for i in sorted(used)}, "tracks_data": {k: doc.tracks_data[k] for k in sorted(w.motion) if k in doc.tracks_data}}
    top = {"OTIO_SCHEMA": "Timeline.1", "name": f"{doc.name} - {seq.name}" if seq.id != "main" else doc.name, "global_start_time": None, "tracks": tracks, "metadata": {KEY: meta}}
    path.write_text(json.dumps(top, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"format": "OpenTimelineIO"}


# --------------------------------------------------------------------------- reading


def secs(t: J | None) -> float:
    return float(t["value"]) / float(t.get("rate") or 1) if t else 0.0


class Reader:
    def __init__(self, d: Draft, top: J):
        self.d = d
        self.meta = (top.get("metadata") or {}).get(KEY) or {}
        self.ids: dict[str, str] = {}  # asset id in the file -> id in the project
        self.seqs: dict[str, Sequence] = {}
        for aid, raw in (self.meta.get("assets") or {}).items():
            self.ids[aid] = self.known(raw).id
        d.data.update(self.meta.get("tracks_data") or {})

    def known(self, raw: J) -> Asset:
        """An asset described by our own metadata."""
        a = Asset.model_validate({"kind": "video", **raw})
        got = self.d.media(a.path, a.name, 0.0 if a.kind == "image" else a.duration, **{k: getattr(a, k) for k in ("kind", "width", "height", "fps", "has_audio")})
        if got.id in self.d.assets:  # new here: keep what was set on it
            got.color, got.tags, got.note = a.color or got.color, a.tags, a.note
        return got

    def media(self, ref: J, g: Grid) -> tuple[Asset, float]:
        """Asset and the timecode (seconds) of its first frame."""
        own = (ref.get("metadata") or {}).get(KEY) or {}
        rng = ref.get("available_range")
        start = secs(rng["start_time"]) if rng else 0.0
        if own.get("asset"):
            return self.known(own["asset"]), start
        url = ref.get("target_url") or ref.get("target_url_base", "")
        if ref.get("OTIO_SCHEMA", "").startswith("ImageSequenceReference"):
            raise UserError(f"image sequence {ref.get('name_prefix') or url}")
        if not url:
            raise UserError("no media reference")
        still = Path(dx.path_from(url)).suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".psd", ".webp", ".heic"}
        rate = float(rng["duration"]["rate"]) if rng else g.fps
        a = self.d.media(url, ref.get("name") or "", 0.0 if still or not rng else secs(rng["duration"]), still=still, fps=0.0 if still else round(rate, 3), has_audio=True, width=1920, height=1080)
        if start == 0.0 and Path(a.path).exists():
            start = float(dx.media_of(a).start) if rng is None else 0.0
        return a, start

    # ---- structure

    def stack(self, el: J, name: str) -> Sequence:
        own = ((el.get("metadata") or {}).get(KEY) or {}).get("sequence") or {}
        old = own.get("id")
        if old and old in self.seqs:
            return self.seqs[old]
        rate = dx.rate_of(float(own["fps"])) if own.get("fps") else self.find_rate(el) or Fraction(30)
        w, h = own.get("width") or 0, own.get("height") or 0
        if not w:
            w, h = self.find_size(el)
        s = self.d.sequence(own.get("name") or el.get("name") or name, w, h, rate)
        if own:
            keep = {k: v for k, v in own.items() if k in Sequence.model_fields and k not in ("id", "name", "tracks", "markers", "width", "height", "fps")}
            fresh = Sequence.model_validate({**keep, "id": s.id, "name": s.name, "width": own.get("width", 1920), "height": own.get("height", 1080), "fps": own.get("fps", 30.0)})
            for k in Sequence.model_fields:
                setattr(s, k, getattr(fresh, k))
        if old:
            self.seqs[old] = s
        g = Grid(s.fps)
        kids = el.get("children") or []
        if kids and not any(k.get("OTIO_SCHEMA", "").startswith("Track.") for k in kids):  # a stack of bare clips
            kids = [{"OTIO_SCHEMA": "Track.1", "kind": "Video", "children": [k]} for k in kids]
        for t in kids:
            if t.get("OTIO_SCHEMA", "").startswith("Track."):
                s.tracks.append(self.track(s, t, g))
            else:
                s.tracks.append(self.track(s, {"kind": "Video", "children": [t]}, g))
        if not s.tracks:
            s.tracks.append(Track(id="v1", name="Main"))
        for m in [*(el.get("markers") or []), *(x for t in kids for x in t.get("markers") or [])]:
            s.markers.append(self.marker(m, g))
        s.markers.sort(key=lambda m: m.t)
        return s

    @staticmethod
    def find_rate(el: J) -> Fraction | None:
        todo = [el]
        while todo:
            e = todo.pop(0)
            r = e.get("source_range")
            if r and e.get("OTIO_SCHEMA", "").split(".")[0] in ("Clip", "Gap", "Track", "Stack"):
                return dx.rate_of(float(r["duration"]["rate"]))
            todo += [c for c in e.get("children") or [] if isinstance(c, dict)]
        return None

    def find_size(self, el: J) -> tuple[int, int]:
        todo = [el]
        while todo:
            e = todo.pop(0)
            for ref in [e.get("media_reference"), *(e.get("media_references") or {}).values()]:
                if ref and ref.get("target_url"):
                    try:
                        a, _ = self.media(ref, Grid(30))
                    except UserError:
                        continue
                    if a.width and a.height and a.kind == "video":
                        return a.width, a.height
            todo += e.get("children") or []
        return 1920, 1080

    @staticmethod
    def marker(m: J, g: Grid) -> Marker:
        own = (m.get("metadata") or {}).get(KEY)
        r = m.get("marked_range") or {}
        f, n = g.f(secs(r.get("start_time"))), g.f(secs(r.get("duration")))
        if own:
            k = Marker.model_validate(own)
            if g.f(k.t) != f or g.f(k.duration) != n:
                k.t, k.duration = g.t(f), g.t(n)
            return k
        return Marker(t=g.t(f), duration=g.t(n) if n > 1 else 0.0, name=m.get("name") or "", note=str(m.get("comment") or ""), color=COLORS.get(str(m.get("color")).upper(), "#0A84FF"))

    def track(self, s: Sequence, t: J, g: Grid) -> Track:
        sound = t.get("kind") == "Audio"
        own = ((t.get("metadata") or {}).get(KEY) or {}).get("track") or {}
        n = sum(1 for x in s.tracks if (x.type == "audio") == sound) + 1
        tid = f"{'a' if sound else 'v'}{n}"
        tr = Track.model_validate({**{k: v for k, v in own.items() if k != "clips"}, "type": "audio" if sound else "video", "name": own.get("name", t.get("name") or ""), "id": own.get("id") or tid})
        if any(x.id == tr.id for x in s.tracks):
            tr.id = new_id("t")
        if not own and t.get("enabled") is False:
            tr.muted, tr.hidden = sound, not sound
        at = Fraction(0)
        pending: tuple[J, Fraction] | None = None
        last: Clip | None = None
        for e in t.get("children") or []:
            kind = e.get("OTIO_SCHEMA", "").split(".")[0]
            if kind == "Transition":
                pending = (e, at)
                continue
            f0 = round(at * g.rate)
            length = self.length(e, g)
            at += length
            f1 = round(at * g.rate)
            if kind == "Gap":
                if pending and last:
                    last.transition_out = self.mix(pending[0], g, False)
                pending, last = None, None
                continue
            c = None
            try:
                c = self.clip(s, e, g, f0, f1, sound)
            except UserError as x:
                self.d.skipped.add(f"{e.get('name') or kind}: {x.message}")
            except ValidationError as x:
                self.d.skipped.add(f"{e.get('name') or kind}: {explain(x)}")
            if c is None:
                pending, last = None, None
                continue
            if pending and not ((e.get("metadata") or {}).get(KEY) or {}).get("clip"):
                c.transition_in = self.mix(pending[0], g, last is not None)
            pending, last = None, c
            tr.clips.append(c)
        if pending and last and last.transition_out is None:
            last.transition_out = self.mix(pending[0], g, False)
        return tr

    @staticmethod
    def length(e: J, g: Grid) -> Fraction:
        r = e.get("source_range")
        if r is None:
            refs = e.get("media_references") or {}
            ref = e.get("media_reference") or refs.get(e.get("active_media_reference_key", ""), next(iter(refs.values()), None))
            r = (ref or {}).get("available_range")
        if r is None and e.get("children"):
            kids = [Reader.length(k, g) for k in e["children"] if not k.get("OTIO_SCHEMA", "").startswith("Transition")]
            return max(kids, default=Fraction(0)) if e.get("OTIO_SCHEMA", "").startswith("Stack") else sum(kids, Fraction(0))
        if r is None:
            return Fraction(0)
        rate = dx.rate_of(float(r["duration"].get("rate") or 1))
        return Fraction(r["duration"]["value"]).limit_denominator(10**6) / rate

    def mix(self, e: J, g: Grid, joined: bool) -> Transition:
        own = (e.get("metadata") or {}).get(KEY)
        if own:
            return Transition.model_validate(own)
        a, b = secs(e.get("in_offset")), secs(e.get("out_offset"))
        if e.get("transition_type") not in ("SMPTE_Dissolve", "Dissolve", None):
            self.d.skipped.add(f"transition {e.get('name') or e.get('transition_type')} (read as a cross dissolve)")
        n = max(1, g.f(a + b))
        return Transition(type="crossfade", duration=g.t(n), align=round(a / (a + b), 6) if joined and a + b > 0 else 0.5)

    def clip(self, s: Sequence, e: J, g: Grid, f0: int, f1: int, sound: bool) -> Clip | None:
        if f1 <= f0:
            return None
        own = (e.get("metadata") or {}).get(KEY) or {}
        schema = e.get("OTIO_SCHEMA", "").split(".")[0]
        rng = e.get("source_range")
        start = secs(rng["start_time"]) if rng else None
        if own.get("clip"):
            c = Clip.model_validate(self.renamed(own["clip"]))
            if schema in ("Stack", "Track") and e.get("children") is not None:
                c.sequence = self.stack(e, e.get("name") or "Nested").id
            w0, w1 = own.get("frames") or [f0, f1]
            if [w0, w1] != [f0, f1]:
                self.retimed(c, e, g, f0, f1, w1 - w0, start)
            c.enabled = e.get("enabled", True)
            return c
        d: J = {"start": g.t(f0), "duration": round(g.t(f1) - g.t(f0), 6), "name": e.get("name") or None, "enabled": e.get("enabled", True)}
        tc = 0.0
        if schema in ("Stack", "Track"):
            if sound:
                raise UserError("nested sound-only stack")
            d |= {"kind": "sequence", "sequence": self.stack(e if schema == "Stack" else {"children": [e], "name": e.get("name")}, e.get("name") or "Nested").id}
        else:
            refs = e.get("media_references") or {}
            ref = e.get("media_reference") or refs.get(e.get("active_media_reference_key", ""), next(iter(refs.values()), None)) or {}
            if ref.get("OTIO_SCHEMA", "").startswith("GeneratorReference"):
                self.d.skipped.add(f"generator {ref.get('generator_kind') or ref.get('name')} (read as a solid colour)")
                return Clip.model_validate({**d, "kind": "solid"})
            a, tc = self.media(ref, g)
            d |= {"kind": "audio" if sound else "image" if a.kind == "image" else "video", "asset": a.id}
            if not sound and a.has_audio and self.d_has_audio:
                d["audio"] = {"mute": True}  # programs that write OTIO put the sound on its own tracks
        src = max(0.0, (start if start is not None else tc) - tc)
        d["src_in"] = round(src, 6)
        for fx in e.get("effects") or []:
            name = fx.get("OTIO_SCHEMA", "").split(".")[0]
            k = float(fx.get("time_scalar", 1.0) or 0.0)
            if name == "FreezeFrame" or (name == "LinearTimeWarp" and k == 0):
                d["retime"] = {"freeze": round(src, 6)}
            elif name == "LinearTimeWarp" and k != 1:
                d["retime"] = {"speed": round(abs(k), 6), "reverse": k < 0}
            elif name not in ("LinearTimeWarp",):
                self.d.skipped.add(f"effect {fx.get('effect_name') or fx.get('name') or name}")
        if d.get("kind") == "image":
            d.pop("retime", None)
            d["src_in"] = 0.0
        return Clip.model_validate(d)

    d_has_audio = False

    def renamed(self, raw: J) -> J:
        """Our own clip settings with asset ids of this project."""
        if all(a == b for a, b in self.ids.items()):
            return raw
        return json.loads(json.dumps(raw), object_hook=lambda o: {k: self.ids.get(v, v) if isinstance(v, str) else v for k, v in o.items()})

    def retimed(self, c: Clip, e: J, g: Grid, f0: int, f1: int, n: int, start: float | None) -> None:
        """Another program moved or trimmed the clip."""
        moved = 0.0
        if start is not None and c.kind in ("video", "audio", "sequence") and c.retime.freeze is None:
            ref = e.get("media_reference") or (e.get("media_references") or {}).get("DEFAULT_MEDIA") or {}
            rng = ref.get("available_range")
            src = start - (secs(rng["start_time"]) if rng else 0.0)
            if abs(src - c.src_in) > 1.01 / g.fps and not c.retime.reverse:
                moved = (src - c.src_in) / c.retime.speed
                c.src_in = round(max(0.0, src), 6)
        if moved:
            fresh = shift_keys(c, -moved)
            for k in Clip.model_fields:
                setattr(c, k, getattr(fresh, k))
        c.start = g.t(f0)
        if f1 - f0 != n:
            c.duration = round(g.t(f1) - g.t(f0), 6)


def read(d: Draft, path: Path, options: dict[str, Any]) -> Sequence:
    try:
        top = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise UserError(f"{path.name} is not valid OTIO JSON: {e}") from None
    if not isinstance(top, dict) or "OTIO_SCHEMA" not in top:
        raise UserError(f"{path.name} is not an OpenTimelineIO file")
    kind = top["OTIO_SCHEMA"].split(".")[0]
    if kind == "SerializableCollection":
        top = next((c for c in top.get("children") or [] if c.get("OTIO_SCHEMA", "").startswith("Timeline")), None) or {}
        kind = "Timeline" if top else ""
    if kind not in ("Timeline", "Stack", "Track"):
        raise UserError(f"{path.name} holds no timeline")
    r = Reader(d, top)
    el = top["tracks"] if kind == "Timeline" else top if kind == "Stack" else {"children": [top], "name": top.get("name")}
    r.d_has_audio = any(t.get("kind") == "Audio" and t.get("children") for t in el.get("children") or [])
    return r.stack(el, top.get("name") or path.stem)
