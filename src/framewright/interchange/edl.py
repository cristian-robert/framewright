"""CMX3600 edit decision lists: one file per track, with dissolves, M2 speed lines and clip names."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence, Track, Transition
from ..core.retime import is_plain
from . import dispatch as dx
from .dispatch import Can, Draft, Grid, Lost

CAN = Can("EDL", frozenset({"video", "image", "audio", "null"}), frozenset())
HOUR = 3600  # programme timecode starts at 01:00:00:00, as editors expect
STILL = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".psd", ".webp", ".heic", ".bmp"}


# --------------------------------------------------------------------------- writing


class Writer:
    def __init__(self, doc: Project, seq: Sequence, lost: Lost, warnings: list[str]):
        self.doc, self.seq, self.lost, self.warnings = doc, seq, lost, warnings
        self.g = Grid(seq.fps)
        self.reels: dict[str, str] = {}

    def reel(self, aid: str) -> str:
        """Eight-character reel name, unique per file."""
        if aid not in self.reels:
            base = re.sub(r"[^A-Z0-9_]", "", Path(self.doc.asset(aid).path).stem.upper())[:8] or "AX"
            name, n = base, 2
            while name in self.reels.values() or name == "BL":
                name, n = f"{base[: 8 - len(str(n))]}{n}", n + 1
            self.reels[aid] = name
        return self.reels[aid]

    def source(self, c: Clip) -> tuple[int, float, int]:
        """First source frame (timecode counted at the sequence rate), speed, and frames of source used."""
        g = self.g
        a = self.doc.asset(c.asset or "")
        if a.kind == "image":
            return 0, 1.0, max(1, g.f(c.duration))
        m = dx.media_of(a)
        tc = round(m.start * g.rate)
        r = c.retime
        n = max(1, g.f(c.duration))
        if r.freeze is not None:
            return tc + dx.first_frame(r.freeze, g.fps), 0.0, 1
        if is_plain(r):
            return tc + dx.first_frame(c.src_in, g.fps), 1.0, n
        pts = dx.time_map(c, g.fps)
        if len(pts) > 2:
            self.lost.add("speed ramps (the average speed is written)", c.id)
        lo, hi = min(pts[0][1], pts[-1][1]), max(pts[0][1], pts[-1][1])
        speed = (pts[-1][1] - pts[0][1]) / max(1e-9, c.duration)
        return tc + dx.first_frame(lo, g.fps), speed, max(1, g.f(hi) - g.f(lo))

    def event(self, no: int, reel: str, chan: str, kind: str, src: tuple[int, int], rec: tuple[int, int]) -> str:
        g, h = self.g, HOUR * self.g.base
        return f"{no:03d}  {reel:<8} {chan:<5} {kind:<8} {g.tc(src[0])} {g.tc(src[1])} {g.tc(h + rec[0])} {g.tc(h + rec[1])}"

    def track(self, tr: Track, title: str) -> str:
        g = self.g
        for c in tr.clips:
            if c.kind not in CAN.kinds:
                self.lost.add(f"{c.kind} clips (left out)", c.id)
            elif not c.enabled:
                self.lost.add("switched-off clips (left out)", c.id)
        cuts = [q for q in dx.lay_out(self.seq, tr, CAN.kinds - {"null"}) if q.clip.enabled]
        out = [f"TITLE: {title}"[:78], "FCM: NON-DROP FRAME", ""]
        no = 0
        for i, q in enumerate(cuts):
            c = q.clip
            for what in dx.leftovers(CAN, tr, c).values():
                self.lost.add(what, c.id)
            if any(dx._set(x) for x in (c.opacity, c.transform.scale, c.transform.rotation) if x != 1.0) or c.transform.x != "50%" or c.transform.y != "50%":
                self.lost.add("position, scale, rotation and opacity", c.id)
            if dx._set(c.audio.gain_db) or c.audio.fade_in or c.audio.fade_out:
                self.lost.add("volume and fades", c.id)
            a = self.doc.asset(c.asset or "")
            sound = dx.sounding(self.doc, self.seq, tr, c)
            chan = "AA" if tr.type == "audio" else "AA/V" if sound else "V"
            src, speed, n = self.source(c)
            start, end = q.f0, q.f1
            nxt = cuts[i + 1] if i + 1 < len(cuts) else None
            if nxt and nxt.head and nxt.head.a is q:  # CMX dissolves begin where the outgoing event ends
                end = nxt.head.f0
            first, last = src, src + n
            if speed == 1.0:
                first += (q.head.f0 - q.f0) if q.head else 0
                last = src + (end - q.f0)
            elif q.head and q.head.a or end != q.f1:
                self.warnings.append(f"Clip {c.id} is retimed and dissolves: the source timecodes of that event are approximate")
            first = max(0, first)
            no += 1
            name = dx.clip_name(self.doc, c)
            if q.head:
                m = q.head
                if m.spec.type not in dx.DISSOLVES:
                    self.lost.add(f"transition {m.spec.type} (written as a dissolve)", c.id)
                prev = m.a
                if prev and prev.clip.asset:
                    ps, pv, pn = self.source(prev.clip)
                    at = ps + (m.f0 - prev.f0) if pv == 1.0 else ps + pn
                    out.append(self.event(no, self.reel(prev.clip.asset), chan, "C", (at, at), (m.f0, m.f0)))
                else:
                    out.append(self.event(no, "BL", chan, "C", (0, 0), (m.f0, m.f0)))
                start = m.f0
                out.append(self.event(no, self.reel(a.id), chan, f"D    {m.f1 - m.f0:03d}", (first, last), (start, end)))
                out.append("* BLEND, DISSOLVE")
                if prev:
                    out.append(f"* FROM CLIP NAME: {dx.clip_name(self.doc, prev.clip)}")
                out.append(f"* TO CLIP NAME: {name}")
                out.append(f"* FRAMEWRIGHT CUT: {g.tc(HOUR * g.base + q.f0)}")
            else:
                out.append(self.event(no, self.reel(a.id), chan, "C", (first, last), (start, end)))
            if speed != 1.0:
                fps = speed * g.fps
                entry = first if speed >= 0 else last - 1
                out.append(f"M2   {self.reel(a.id):<8}  {'-' if fps < 0 else ''}{abs(fps):05.1f}                {g.tc(entry)}")
            if not q.head:
                out.append(f"* FROM CLIP NAME: {name}")
            if speed == 0.0:
                out.append("* * FREEZE FRAME")
            elif speed != 1.0:
                out.append(f"* FRAMEWRIGHT SPEED: {speed:.6f} FROM {dx.time_map(c, g.fps)[0][1]:.6f}")
            out.append(f"* SOURCE FILE: {a.path}")
            if q.tail and not q.tail.b:
                no += 1
                m = q.tail
                out.append(self.event(no, self.reel(a.id), chan, "C", (last, last), (m.f0, m.f0)))
                out.append(self.event(no, "BL", chan, f"D    {m.f1 - m.f0:03d}", (0, m.f1 - m.f0), (m.f0, m.f1)))
                out.append("* BLEND, DISSOLVE")
                out.append(f"* FROM CLIP NAME: {name}")
        return "\r\n".join(out) + "\r\n"


def write(doc: Project, seq: Sequence, path: Path, lost: Lost, warnings: list[str], options: dict[str, Any]) -> dict[str, Any]:
    seq = dx.unloop(doc, seq)
    tracks = [t for t in seq.tracks if any(c.kind in CAN.kinds - {"null"} for c in t.clips)]
    if want := options.get("track"):
        tracks = [t for t in seq.tracks if want in (t.id, t.name)]
        if not tracks:
            raise UserError(f"No track {want!r}", f"Tracks: {', '.join(t.id for t in seq.tracks)}")
    if not tracks:
        raise UserError("No track has media clips an EDL can list", 'options={"flatten": true} renders titles and graphics to files first')
    dx.report_sequence(lost, seq)
    if seq.markers:
        lost.add("markers")
    w = Writer(doc, seq, lost, warnings)
    if any(a.fps and abs(a.fps - seq.fps) > 0.02 for t in tracks for c in t.clips if c.asset for a in [doc.asset(c.asset)]):
        warnings.append("Some media runs at another frame rate than the sequence; its source timecodes are counted at the sequence rate")
    if w.g.ntsc and w.g.base in (30, 60):
        warnings.append("Timecodes are non-drop-frame")
    files = {}
    for i, t in enumerate(tracks):
        p = path if i == 0 else path.with_name(f"{path.stem}_{t.id}{path.suffix}")
        p.write_text(w.track(t, f"{doc.name} {t.name or t.id}"), encoding="utf-8", newline="")
        files[t.id] = str(p)
    return {"format": "CMX3600", "files": files}


# --------------------------------------------------------------------------- reading

EVENT = re.compile(
    r"^\s*(\d+)\s+(\S+)\s+(AA/V|A\d*/V|AA|A\d*|B|V\d*|NONE)\s+(C|D|K\s*[BO]?|W\d+)\s*(\d+)?\s+"
    r"(\d+:\d+:\d+[:;.]\d+)\s+(\d+:\d+:\d+[:;.]\d+)\s+(\d+:\d+:\d+[:;.]\d+)\s+(\d+:\d+:\d+[:;.]\d+)", re.IGNORECASE,
)  # fmt: skip


def read(d: Draft, path: Path, options: dict[str, Any]) -> Sequence:
    text = path.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    rows: list[dict[str, Any]] = []
    title, drop = path.stem, None
    for line in text.split("\n"):
        s = line.strip()
        if m := re.match(r"TITLE:\s*(.*)", s, re.IGNORECASE):
            title = m[1].strip() or title
        elif s.upper().startswith("FCM:"):
            drop = "NON" not in s.upper()
        elif m := EVENT.match(line):
            rows.append({"no": m[1], "reel": m[2], "chan": m[3].upper(), "kind": m[4].upper()[:1], "len": int(m[5] or 0), "tc": m.groups()[5:9], "notes": [], "m2": None})
        elif rows and s.upper().startswith("M2"):
            if m := re.search(r"\s(-?\d+(?:\.\d+)?)\s+\d+:\d+", s):
                rows[-1]["m2"] = float(m[1])
        elif rows and s.startswith("*"):
            rows[-1]["notes"].append(s.lstrip("* ").strip())
    if not rows:
        raise UserError(f"{path.name} has no edit events", "Only CMX3600-style EDLs are read")
    top = max(int(re.split(r"[:;.]", t)[3]) for r in rows for t in r["tc"])
    fps = options.get("fps")
    if not fps:  # an EDL does not say its rate: use the media's, else what the frame numbers allow
        fps = next((a.fps for r in rows for a in [_find(d, r, 0.0, None)] if a is not None and a.fps and a.fps > top), None) or next(x for x in (24, 25, 30, 50, 60, 120) if x > top)
        d.skipped.add(f"frame rate is not stored in an EDL: {fps:g} fps assumed (options.fps sets it)")
    g = Grid(float(fps))
    media = [_find(d, r, 0.0, None) for r in rows]
    size = next(((a.width, a.height) for a in media if a and a.kind == "video" and a.width), (1920, 1080))
    seq = d.sequence(title, *size, g.rate)
    parse = lambda t: dx.parse_tc(t, g.base, drop if ";" not in t else True)
    zero = min(parse(r["tc"][2]) for r in rows)
    hour = zero // (HOUR * g.base) * HOUR * g.base
    zero = hour if zero - hour < 300 * g.base else zero  # programmes start on the hour, or at a leader just before it
    tracks: dict[str, Track] = {}
    last: dict[str, Clip] = {}
    for i, r in enumerate(rows):
        a0, a1, r0, r1 = (parse(t) for t in r["tc"])
        r0, r1 = r0 - zero, r1 - zero
        chans = _channels(r["chan"])
        key = "v" if "V" in chans else "a"
        black = r["reel"].upper() in ("BL", "BLACK")
        if r1 <= r0:
            continue  # the zero-length "from" half of a dissolve
        prev = last.get(key)
        joined = prev is not None and abs(prev.end - g.t(r0)) < 0.5 / g.fps
        if black:
            if r["kind"] != "C" and joined and prev:
                prev.duration = round(g.t(r1) - prev.start, 6)
                prev.transition_out = Transition(type="crossfade", duration=g.t(r["len"]))
            last.pop(key, None)
            continue
        notes = {k.strip().upper(): v.strip() for n in r["notes"] if ":" in n for k, v in [n.split(":", 1)]}
        cut = notes.get("FRAMEWRIGHT CUT") if r["kind"] != "C" else None
        shift = max(0, parse(cut) - zero - r0) if cut else 0  # frames of dissolve before the real cut
        asset = media[i]
        if asset is None:
            asset = _find(d, r, (a1 - a0) / g.fps, g)
        assert asset is not None
        m = dx.media_of(asset)
        tc = Fraction(round(m.start * g.rate)) / g.rate
        src = float(max(Fraction(0), g.s(a0) - tc))
        dur = round(g.t(r1) - g.t(r0), 6)
        c = Clip.model_validate({"kind": "audio" if key == "a" else "image" if asset.kind == "image" else "video", "asset": asset.id, "start": g.t(r0), "duration": dur, "src_in": round(src, 6), "name": notes.get("TO CLIP NAME") or notes.get("FROM CLIP NAME")})
        freeze = any("FREEZE FRAME" in n.upper() for n in r["notes"]) or r["m2"] == 0
        if c.kind == "image":
            c.src_in = 0.0
        elif freeze:
            c.retime.freeze = c.src_in
        elif sp := re.match(r"(-?[\d.]+) FROM (-?[\d.]+)", notes.get("FRAMEWRIGHT SPEED", "")):
            k = float(sp[1])
            at = float(sp[2]) - k * g.t(shift)
            f = dx.retime_from([(0.0, at), (dur, at + k * dur)], dur, g.fps)
            c = Clip.model_validate({**c.model_dump(), **f, "id": c.id})
        elif r["m2"] is not None and a1 > a0 and abs(r["m2"] - g.fps) > 0.05:
            k = (a1 - a0) / (r1 - r0)
            k = k if abs(k * g.fps - abs(r["m2"])) < 0.6 else abs(r["m2"]) / g.fps
            c.retime.speed, c.retime.reverse = round(k, 6), r["m2"] < 0
        if key == "v" and asset.has_audio and "A" not in chans:
            c.audio.mute = True
        if r["kind"] != "C":
            if r["kind"] == "W":
                d.skipped.add("wipes (read as dissolves)", c.id)
            c.transition_in = Transition(type="crossfade", duration=g.t(r["len"]), align=round(shift / max(1, r["len"]), 6) if joined else 0.5)
            if shift and joined and prev:  # put the cut back in the middle of the dissolve
                prev.duration = round(prev.duration + g.t(shift), 6)
                c = dx.tl.head_cut(c, g.t(shift), g.fps)
            elif joined:
                c.transition_in.align = 0.0
        tr = tracks.get(key)
        if tr is None:
            tr = tracks[key] = Track(id=f"{key}1", type="audio" if key == "a" else "video", name="Main" if key == "v" else "Audio")
            seq.tracks.append(tr)
        if dx.tl.overlaps(tr, c.start, c.end):
            tr = dx.tl.free_track(seq, c.start, c.end, "audio" if key == "a" else "video")
        tr.clips.append(c)
        last[key] = c
    if not seq.tracks:
        raise UserError(f"{path.name} lists only black")
    return seq


def _channels(s: str) -> set[str]:
    if s == "B":
        return {"A", "V"}
    return ({"V"} if "V" in s else set()) | ({"A"} if "A" in s else set())


def _find(d: Draft, r: dict[str, Any], duration: float, g: Grid | None) -> Any:
    """The media of an event, by path, clip name or reel. Without a grid only existing files count."""
    if r["reel"].upper() in ("BL", "BLACK"):
        return None
    notes = {k.strip().upper(): v.strip() for n in r["notes"] if ":" in n for k, v in [n.split(":", 1)]}
    refs = [notes.get(k) for k in ("SOURCE FILE", "FROM FILE", "FROM CLIP", "TO CLIP NAME", "FROM CLIP NAME")] + [r["reel"]]
    names = [x for x in refs if x]
    for n in names:
        same = next((a for a in d.st.doc.assets.values() if n in (a.path, a.name) or Path(a.path).stem.lower() == n.lower()), None)
        if same:
            return d.media(same.path, same.name)
        if (n.startswith("/") and Path(n).is_file()) or d._candidates(n):
            return d.media(n, Path(n).name)
    if g is None:
        return None
    n = names[0]
    return d.media(n, Path(n).name, 0.0, still=Path(n).suffix.lower() in STILL, has_audio="A" in _channels(r["chan"]), width=1920, height=1080, fps=g.fps)
