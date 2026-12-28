"""Tracks, sequences, nesting, markers, layout."""

from __future__ import annotations

from typing import Any, Literal

from ..core import hosts
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Bus, Camera, Clip, Marker, Sequence, Track, new_id
from ..core.timecode import snap
from ..media.shown import alike, covers_for, doubt, refusal, way_out
from .clips import Ref
from .fields import tidy
from .registry import Ed, new_clip, op
from .values import settled


@op("structure")
def add_track(ed: Ed, type: Literal["video", "audio"] = "video", name: str = "", id: str | None = None, below: str | None = None, bus: str | None = None) -> dict[str, Any]:
    """New track. Later video tracks draw on top. below: put it under this track. bus: dialogue, music, sfx or your own."""
    ids = {t.id for t in ed.seq.tracks}
    if id is None:
        n = 1
        while f"{type[0]}{n}" in ids:
            n += 1
        id = f"{type[0]}{n}"
    if id in ids:
        raise UserError(f"Track {id} already exists")
    tr = Track(id=id, type=type, name=name or id, bus=bus)
    if below:
        ed.seq.tracks.insert(ed.seq.tracks.index(ed.track(below)), tr)
    elif type == "video":
        last = max((i for i, t in enumerate(ed.seq.tracks) if t.type == "video"), default=-1)
        ed.seq.tracks.insert(last + 1, tr)
    else:
        ed.seq.tracks.append(tr)
    return {"track": id}


@op("structure")
def set_track(ed: Ed, track: str, values: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """Change a track, for example {"op":"set_track","track":"a1","gain_db":"-6 dB"} (relative) or gain_db: -12 (exactly that): name, muted, hidden, solo, locked, opacity, blend, gain_db, pan, bus, pinned (ignore camera), effects, audio_fx,
    sends={"room": -12} (a copy to a shared effect bus made with set_bus(name="room", fx=["reverb"])),
    duck={"under": ["dialogue"], "target_db": 17}, surround (place in a 5.1 export: "voice", "music", "effects", "ambience", "front", "rear" or
    {"x": -1..1, "y": -1 behind..1 front}, animatable; without it the bus decides)."""
    from ..audio.surround import check

    tr = ed.track(track)
    d = tr.model_dump(mode="json") | tidy({k: settled(tr, k, v, ed.look) for k, v in {**(values or {}), **fields}.items()}, ed.fps, ed.seq.end() or 1)
    new = Track.model_validate(d)
    check(new.surround)
    if new.sends and (new.bus or "main") in new.sends:
        raise UserError(f"{tr.id} already plays through {new.bus or 'main'!r}", "Send to another bus, for example one with a reverb: set_bus(name='room', fx=[...])")
    if quiet := [b for b in new.sends if not any(q.name == b and q.fx for q in ed.seq.buses)]:
        ed.warn(f"Bus {', '.join(quiet)} has no effects yet, so the send only makes this track louder: set_bus(name='{quiet[0]}', fx=['reverb'])")
    ed.seq.tracks[ed.seq.tracks.index(tr)] = new
    return {"track": tr.id}


@op("structure")
def remove_track(ed: Ed, track: str) -> dict[str, Any]:
    """Delete a track and its clips."""
    tr = ed.track(track)
    ed.seq.tracks.remove(tr)
    return {"removed": tr.id, "clips": len(tr.clips)}


@op("structure")
def move_track(ed: Ed, track: str, to: int) -> dict[str, Any]:
    """Change stacking order. 0 = bottom."""
    tr = ed.track(track)
    ed.seq.tracks.remove(tr)
    ed.seq.tracks.insert(max(0, min(len(ed.seq.tracks), to)), tr)
    return {"order": [t.id for t in ed.seq.tracks]}


@op("structure")
def set_sequence(ed: Ed, values: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """Change sequence settings: name, width, height, fps, background, duration, loudness (LUFS or null), true_peak, loops, master_gain_db,
    master_fx, buses, effects (over everything), camera={x, y, zoom, rotation, shake}. Use op resize to also adapt the clips to a new shape."""
    vals = tidy({k: settled(ed.seq, k, v, ed.look) for k, v in {**(values or {}), **fields}.items()}, ed.fps, ed.seq.end() or 1)
    if "tracks" in vals or "id" in vals:
        raise UserError("tracks and id cannot be set here")
    d = ed.seq.model_dump(mode="json") | vals
    new = Sequence.model_validate(d)
    for k in vals:
        setattr(ed.seq, k, getattr(new, k))
    if "fps" in vals:
        ed.seq.own_rate = True
        tl.at_rate(ed.seq, new.fps)
    return {"sequence": ed.seq.id, "set": list(vals)}


def _inside(v: float, half: float, size: float) -> float:
    """A middle that keeps something of this half size on the canvas, with a little room at the edge."""
    edge = 0.03 * size
    return max(half + edge, min(size - half - edge, v)) if 2 * half <= size - 2 * edge else size / 2


@op("structure")
def resize(ed: Ed, width: int, height: int, fit: Literal["cover", "contain", "blur"] = "cover", screens: Literal["follow", "plain"] = "follow") -> dict[str, Any]:
    """Change the canvas shape (16:9 to 9:16, 1:1, ...) and adapt everything: media refit (cover crops, contain shows all,
    blur fills behind), positions keep their relative place, text and shapes scale with the short side. Screen recordings that would be cropped
    are aimed shot by shot at what is tapped, clicked or typed, and are never enlarged beyond their own pixels (screens="plain" crops the middle);
    devices and windows keep their shape and stay on the canvas. For subject-following crops run media_tool reframe_path and op reframe afterwards."""
    from . import _screen as sc
    from .clips import in_window, picture_box
    from .devices import outline

    s = ed.seq
    W, H = s.width, s.height
    kx, ky = width / W, height / H
    k = min(width, height) / min(W, H)

    def scale(v: Any, f: float) -> Any:
        if isinstance(v, bool) or isinstance(v, str) or v is None:
            return v
        if isinstance(v, (int, float)):
            return round(v * f, 4)
        if isinstance(v, dict) and "kf" in v:
            return {**v, "kf": [{**q, "v": scale(q["v"], f)} for q in v["kf"]], **({"base": scale(v["base"], f)} if "base" in v else {})}
        if isinstance(v, dict) and "expr" in v:
            return {"expr": f"({v['expr']})*{f:.5f}", **({"value": v["value"]} if "value" in v else {})}
        return v

    for c in (c for tr in s.tracks for c in tr.clips if isinstance(c.size, list)):  # "18%" of the old canvas, so that it grows and moves like everything else
        c.size = [round(float(q[:-1]) / 100 * side, 3) if isinstance(q, str) else q for q, side in zip(c.size, (W, H), strict=False)]
    from .frames import again, framed

    kept = [c for tr in s.tracks for c in tr.clips if framed(c)]  # laid out anew below
    pics = [c for tr in s.tracks if tr.type == "video" for c in tr.clips if not any(c is q for q in kept) and c.kind in ("video", "image", "html", "sequence", "svg")]
    # windows and devices that belong together keep their arrangement, and the whole of it stays on the canvas
    still = lambda c: c.size is not None and not any(isinstance(v, dict) for v in (c.size, c.transform.x, c.transform.y, c.transform.scale)) and c.transform.corners is None  # noqa: E731
    sets: list[list[Clip]] = []
    for c in pics:
        if c.device is None and not (still(c) and in_window(ed, c)) or not still(c):
            continue
        mine = next((g for g in sets if any(q.start < c.end - 1e-3 and q.end > c.start + 1e-3 for q in g)), None)
        sets.append([c]) if mine is None else mine.append(c)
    move: dict[str, tuple[float, float, float]] = {}  # clip -> scale, new x, new y
    for g in sets:
        bs = [outline(ed, c) for c in g]
        x0, y0, x1, y1 = min(b[0] for b in bs), min(b[1] for b in bs), max(b[0] + b[2] for b in bs), max(b[1] + b[3] for b in bs)
        for tr in s.tracks:  # a line of text tied to a device needs its room too
            for q in tr.clips:
                p, host = (q.follow or {}).get("point"), next((c for c in g if c.id == (q.follow or {}).get("clip")), None)
                if q.kind == "text" and q.text and p and host is not None and isinstance(q.text.size, (int, float)):
                    _, py, _, ph = picture_box(ed, host)
                    half = 0.75 * float(q.text.size) * max(1.0, k)
                    y0, y1 = min(y0, py + float(p[1]) * ph - half), max(y1, py + float(p[1]) * ph + half)
        w, h, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        room = min(1.0, max(0.94, w / W)), min(1.0, max(0.94, h / H))  # what was cut by the edge before may be again
        most = min(room[0] * width / w, room[1] * height / h)
        ids = {c.id for c in g}
        alone = abs(cx - W / 2) < 0.03 * W and not any(
            c.id not in ids and c.start < max(q.end for q in g) - 0.05 and c.end > min(q.start for q in g) + 0.05 and (c.follow or {}).get("clip") not in ids and c.kind in ("text", "captions", "image", "html", "svg")
            for tr in s.tracks if tr.type == "video" for c in tr.clips
        )  # fmt: skip
        f = min(most, max(w / W, h / H) / max(w / width, h / height)) if alone else min(most, k)
        nx, ny = _inside(cx * kx, w * f / 2, width), _inside(cy * ky, h * f / 2, height)
        for c in g:
            px, py, pw, ph = picture_box(ed, c)
            move[c.id] = (f, nx + (px + pw / 2 - cx) * f, ny + (py + ph / 2 - cy) * f)
    aim: list[Clip] = []
    for tr in s.tracks:
        for c in tr.clips:
            tf = c.transform
            if any(c is q for q in kept):
                continue
            if c.id in move:
                f, nx, ny = move[c.id]
                c.size = [None if q is None else scale(q, f) for q in c.size] if isinstance(c.size, list) else scale(c.size, f)
                ax, ay = tf.anchor if isinstance(tf.anchor, list) else (tf.anchor, tf.anchor)
                _, _, bw, bh = picture_box(ed, c)
                tf.x, tf.y = round(nx + (ax - 0.5) * bw, 3), round(ny + (ay - 0.5) * bh, 3)
                c.radius = scale(c.radius, f)
                if c.border:
                    c.border.width = scale(c.border.width, f)
                for e in c.effects:
                    if e.type == "drop_shadow":
                        e.params = {n: scale(v, f) if n in ("blur", "distance", "spread") else v for n, v in e.params.items()}
                continue
            full = c.kind in ("video", "image", "sequence") and c.size is None and (tf.scale == 1.0 or isinstance(tf.scale, dict))
            if full and fit == "cover" and screens == "follow" and c.kind in ("video", "image") and c.view is None and sc.is_screen(ed, c):
                if sc.calm(ed, c):
                    ed.warn(f"The zooms of {c.id} were made for the old shape and are gone; run screen_polish or readable on it again")
                aim.append(c)
            tf.x, tf.y = scale(tf.x, kx), scale(tf.y, ky)
            if full:
                c.fit = "contain" if fit == "blur" else fit
                if fit == "blur" and c.background is None:
                    c.background = Clip(kind="video", background={"type": "blur"}).background  # type: ignore[arg-type]
                if fit != "blur" and not (c.background and c.background.type == "edge"):  # room above a head goes along
                    c.background = None
            elif c.kind == "chart":  # it lays itself out again in the same share of the new canvas
                if isinstance(c.size, list):
                    c.size = [None if q is None else scale(q, f) for q, f in zip(c.size, (kx, ky))]
            elif c.size is not None:
                c.size = [None if q is None else scale(q, k) for q in c.size] if isinstance(c.size, list) else scale(c.size, k)
            elif c.kind in ("text", "shape"):
                tf.scale = scale(tf.scale, k) if not isinstance(tf.scale, list) else [q * k for q in tf.scale]
                for n in ("max_width", "max_height"):  # a share of the canvas is measured before the scale, so it takes the scale back
                    v = getattr(c.text, n) if c.text and k != 1 else None
                    if isinstance(v, str) and v.strip().endswith("%"):
                        setattr(c.text, n, f"{float(v.strip()[:-1]) / k:.4g}%")
            c.radius = scale(c.radius, k)
    s.width, s.height = width, height
    for c in kept:
        again(ed, c)
    aimed = [sc.keep_in_view(ed, c) for c in aim]
    ed.warn("Check overlay positions after a resize; safe areas differ between shapes.")
    return {"size": f"{width}x{height}", **({"screens": aimed} if aimed else {})}


def duplicate(seq: Sequence, id: str, name: str) -> tuple[Sequence, dict[str, str]]:
    """A copy of a timeline whose clips have ids of their own, and which new id belongs to which old one."""
    names = {c.id: new_id("c") for t in seq.tracks for c in t.clips}
    s = hosts.renamed(seq, names)
    s.id, s.name = id, name
    return s, names


@op("structure")
def add_sequence(ed: Ed, name: str, width: int | None = None, height: int | None = None, fps: float | None = None, id: str | None = None, copy_of: str | None = None, activate: bool = False) -> dict[str, Any]:
    """New timeline in the project (another version, a nested scene, a cut-down). copy_of duplicates an existing one."""
    sid = id or new_id("s")
    if sid in ed.doc.sequences:
        raise UserError(f"Sequence {sid} already exists")
    if copy_of:
        s, _ = duplicate(ed.doc.seq(copy_of), sid, name)
    else:
        s = Sequence(id=sid, name=name, width=width or ed.seq.width, height=height or ed.seq.height, fps=fps or ed.seq.fps, own_rate=fps is not None or ed.seq.own_rate, tracks=[Track(id="v1", name="Main"), Track(id="v2", name="Overlay"), Track(id="a1", type="audio", name="Music", bus="music")])
    ed.doc.sequences[sid] = s
    if activate:
        ed.doc.active = sid
    return {"sequence": sid}


@op("structure")
def remove_sequence(ed: Ed, sequence: str) -> dict[str, Any]:
    """Delete a timeline that nothing else uses."""
    s = ed.doc.seq(sequence)
    users = [x.id for x in ed.doc.sequences.values() for t in x.tracks for c in t.clips if c.sequence == s.id]
    if users:
        raise UserError(f"Sequence {s.id} is nested in {', '.join(users)}")
    if len(ed.doc.sequences) == 1:
        raise UserError("A project needs at least one sequence")
    del ed.doc.sequences[s.id]
    if ed.doc.active == s.id:
        ed.doc.active = next(iter(ed.doc.sequences))
    return {"removed": s.id}


@op("structure")
def activate(ed: Ed, sequence: str) -> dict[str, Any]:
    """Make a sequence the default one for later calls."""
    ed.doc.active = ed.doc.seq(sequence).id
    return {"active": ed.doc.active}


@op("structure")
def nest(ed: Ed, clip: Ref, name: str = "Nested") -> dict[str, Any]:
    """Turn clips into one compound clip, so effects, transitions or speed apply to them as a unit. Marks, pointers and labels that follow one of
    them, and clips they depend on, come along."""
    hits = ed.select(clip)
    chosen = {c.id for _, c in hits}
    if more := hosts.family(ed.seq, chosen) - chosen:
        hits += [(t, c) for t in ed.seq.tracks for c in t.clips if c.id in more]
        ed.warn(f"{', '.join(f'{c.id} ({c.name or c.kind})' for _, c in hits if c.id in more)} came along: they belong to the clips that were nested")
    a, b = min(c.start for _, c in hits), max(c.end for _, c in hits)
    sid = new_id("s")
    sub = Sequence(id=sid, name=name, width=ed.seq.width, height=ed.seq.height, fps=ed.fps, background="#00000000", loudness=None)
    tmap: dict[str, Track] = {}
    for tr in ed.seq.tracks:
        for t2, c in hits:
            if t2 is tr:
                if tr.id not in tmap:
                    tmap[tr.id] = Track(id=tr.id, type=tr.type, name=tr.name, bus=tr.bus, duck=tr.duck, gain_db=tr.gain_db)
                    sub.tracks.append(tmap[tr.id])
                tr.clips.remove(c)
                c.start = snap(c.start - a, ed.fps)
                tmap[tr.id].clips.append(c)
    ed.doc.sequences[sid] = sub
    host = next((t for t, c in hits if t.type == "video"), None)
    n = new_clip(kind="sequence", sequence=sid, start=a, duration=round(b - a, 6), name=name)
    if host is None or tl.overlaps(host, a, b):
        host = tl.free_track(ed.seq, a, b, "video", ed.seq.tracks.index(host) if host else 0)
    ed.put(host, n, "error")
    ed.touched.append(n.id)
    return {"clip": n.id, "sequence": sid}


@op("structure")
def unnest(ed: Ed, clip: str) -> dict[str, Any]:
    """Replace a compound clip by its contents."""
    tr, c = ed.find(clip)
    if c.kind != "sequence":
        raise UserError(f"{c.id} is not a nested sequence")
    if c.retime.speed != 1 or c.retime.ramp or c.retime.reverse:
        raise UserError("Set the nested clip back to normal speed first")
    sub = ed.doc.seq(c.sequence)
    tr.clips.remove(c)
    made = []
    base = ed.seq.tracks.index(tr)
    sub = hosts.renamed(sub, {q.id: new_id("c") for t in sub.tracks for q in t.clips})
    had = hosts.look(sub)
    for t in sub.tracks:
        for n in t.clips:
            n.start = snap(c.start + n.start - c.src_in, ed.fps)
        t.clips = [n for n in t.clips if n.end > c.start and n.start < c.end]
    for x in hosts.settle(sub, had):  # it hung on something outside the part that was shown
        ed.warn(x)
    for t in sub.tracks:
        for n in t.clips:
            ed.put(tl.free_track(ed.seq, n.start, n.end, n.kind, 0 if t.type == "audio" else base), n, "error")
            made.append(n.id)
    ed.touched += made
    return {"clips": made}


@op("structure")
def marker(ed: Ed, at: Any, name: str = "", kind: Literal["marker", "chapter", "beat", "todo", "comment"] = "marker", duration: Any = 0, color: str = "#0A84FF", note: str = "") -> dict[str, Any]:
    """Add a marker. kind="chapter" markers are written into MP4/MOV exports. at: a time or a spoken word ("@publish"), or a list."""
    ids = []
    for t in at if isinstance(at, list) else [at]:
        m = Marker(t=ed.time(t), duration=ed.length(duration, ed.time(t)), name=name, color=color, kind=kind, note=note)
        ed.tie(m, "marker", t)
        ed.seq.markers.append(m)
        ids.append(m.id)
    ed.seq.markers.sort(key=lambda m: m.t)
    return {"markers": ids if len(ids) < 20 else len(ids)}


@op("structure")
def remove_markers(ed: Ed, kind: str | None = None, id: str | None = None) -> dict[str, Any]:
    """Delete markers by id or kind (or all)."""
    n = len(ed.seq.markers)
    ed.seq.markers = [m for m in ed.seq.markers if (id and m.id != id) or (kind and m.kind != kind)]
    return {"removed": n - len(ed.seq.markers)}


@op("structure")
def camera(ed: Ed, values: dict[str, Any] | None = None, clear: bool = False, **fields: Any) -> dict[str, Any]:
    """Animate a camera over all unpinned tracks: x, y (canvas point it looks at), zoom, rotation, shake (px), motion_blur, rotate_x (tilt, above 0
    seen from higher up), rotate_y (orbit), perspective (distance in px, 1200), aperture (depth of field, 40 = strong) and focus (the transform.z
    that is sharp; op focus moves it to a clip). Times in keyframes are sequence seconds. Clips with transform.z (px, + is closer) stand at
    different depths: they move with parallax and fall out of focus. depth=false switches the shared space off."""
    if clear:
        ed.seq.camera = None
        return {"camera": None}
    now = ed.seq.camera or Camera(depth=True)
    d = now.model_dump(mode="json") | tidy({k: settled(now, k, v, ed.look) for k, v in {**(values or {}), **fields}.items()}, ed.fps, ed.seq.end() or 1)
    ed.seq.camera = Camera.model_validate(d)
    return {"camera": ed.seq.camera.model_dump(exclude_defaults=True)}


@op("audio")
def set_bus(ed: Ed, name: str, gain_db: Any = None, fx: list[Any] | None = None, mute: bool | None = None) -> dict[str, Any]:
    """Configure a mix bus (dialogue, music, sfx, ...). Tracks join it with set_track(bus=...)."""
    b = next((q for q in ed.seq.buses if q.name == name), None)
    if b is None:
        b = Bus(name=name)
        ed.seq.buses.append(b)
    d = b.model_dump(mode="json")
    if gain_db is not None:
        d["gain_db"] = tidy(settled(b, "gain_db", gain_db, ed.look), ed.fps, ed.seq.end() or 1)
    if fx is not None:
        d["fx"] = [{"type": q} if isinstance(q, str) else q for q in fx]
    if mute is not None:
        d["mute"] = mute
    ed.seq.buses[ed.seq.buses.index(b)] = Bus.model_validate(d)
    return {"bus": name, "tracks": [t.id for t in ed.seq.tracks if t.bus == name]}


LAYOUTS: dict[str, Any] = {
    # each cell: x, y, w, h in 0..1 of the canvas
    "split_h": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)], "split_v": [(0, 0, 1, 0.5), (0, 0.5, 1, 0.5)],
    "split_v_60": [(0, 0, 1, 0.6), (0, 0.6, 1, 0.4)], "split_v_40": [(0, 0, 1, 0.4), (0, 0.4, 1, 0.6)], "split_h_70": [(0, 0, 0.7, 1), (0.7, 0, 0.3, 1)],
    "thirds_h": [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)], "thirds_v": [(0, 0, 1, 1 / 3), (0, 1 / 3, 1, 1 / 3), (0, 2 / 3, 1, 1 / 3)],
    "grid_4": [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    "grid_6": [(x / 3, y / 2, 1 / 3, 0.5) for y in range(2) for x in range(3)], "grid_9": [(x / 3, y / 3, 1 / 3, 1 / 3) for y in range(3) for x in range(3)],
    "one_plus_two": [(0, 0, 0.66, 1), (0.66, 0, 0.34, 0.5), (0.66, 0.5, 0.34, 0.5)], "one_plus_three": [(0, 0, 0.75, 1), *[(0.75, i / 3, 0.25, 1 / 3) for i in range(3)]],
    "pip_br": [(0, 0, 1, 1), (0.68, 0.66, 0.28, 0.28)], "pip_bl": [(0, 0, 1, 1), (0.04, 0.66, 0.28, 0.28)], "pip_tr": [(0, 0, 1, 1), (0.68, 0.06, 0.28, 0.28)], "pip_tl": [(0, 0, 1, 1), (0.04, 0.06, 0.28, 0.28)],
    "full": [(0, 0, 1, 1)], "side_by_side_padded": [(0.03, 0.15, 0.46, 0.7), (0.51, 0.15, 0.46, 0.7)], "podcast": [(0.02, 0.04, 0.96, 0.45), (0.02, 0.51, 0.96, 0.45)],
}  # fmt: skip


def into(ed: Ed, c: Clip, cell: tuple[float, float, float, float], focus: Any = (0.5, 0.5)) -> None:
    """Fill a cell (x, y, w, h in px) with a clip's picture, cropped around focus."""
    (cx0, cy0, cw, ch), (fx, fy) = cell, focus
    a = ed.asset(c.asset) if c.asset else None
    mw, mh = (a.width if a else 0) or ed.seq.width, (a.height if a else 0) or ed.seq.height
    k = max(cw / mw, ch / mh)
    vis_w, vis_h = cw / (mw * k), ch / (mh * k)
    left = max(0.0, min(1 - vis_w, fx - vis_w / 2))
    top = max(0.0, min(1 - vis_h, fy - vis_h / 2))
    c.size = [round(mw * k, 2), round(mh * k, 2)]
    c.crop.left, c.crop.right, c.crop.top, c.crop.bottom = (round(q, 5) for q in (left, 1 - vis_w - left, top, 1 - vis_h - top))
    c.transform.scale, c.transform.rotation, c.transform.anchor = 1.0, 0.0, [0.5, 0.5]
    if c.background and c.background.type == "edge":  # room above a head belongs to a picture that fills the frame
        c.background = None
    c.transform.x = round(cx0 + cw / 2 + (0.5 - left - vis_w / 2) * mw * k, 2)
    c.transform.y = round(cy0 + ch / 2 + (0.5 - top - vis_h / 2) * mh * k, 2)


@op("structure")
def layout(ed: Ed, type: str, clip: list[str], gap: float = 0, radius: float = 0, border: float = 0, border_color: str = "#FFFFFF", focus: list[list[float]] | None = None, shadow: bool = False) -> dict[str, Any]:
    """Arrange clips on screen: split_h, split_v, split_v_60, split_h_70, thirds_h, thirds_v, grid_4, grid_6, grid_9, one_plus_two,
    one_plus_three, pip_br, pip_bl, pip_tr, pip_tl, side_by_side_padded, podcast, full. Clips fill their cell (cropped, not
    stretched) in the order given. focus: [x, y] 0..1 per clip to keep in view. Clips must be on different tracks if they overlap in time."""
    if type not in LAYOUTS:
        raise UserError(f"Unknown layout {type!r}", f"Layouts: {', '.join(LAYOUTS)}")
    cells = LAYOUTS[type]
    if len(clip) > len(cells):
        raise UserError(f"{type} has {len(cells)} cells, got {len(clip)} clips")
    W, H = ed.seq.width, ed.seq.height
    out = []
    for i, ref in enumerate(clip):
        _, c = ed.find(ref)
        x, y, w, h = cells[i]
        g = gap / 2 if not (x == 0 and y == 0 and w == 1 and h == 1) else 0
        if c.device is not None:  # whole, inside its cell
            from .devices import place

            place(ed, c, (x + w / 2) * W, (y + h / 2) * H, 0.92 * w * W - 2 * g, 0.92 * h * H - 2 * g)
            ed.touched.append(c.id)
            out.append({"clip": c.id, "cell": [round(q) for q in (x * W, y * H, w * W, h * H)]})
            continue
        cx0, cy0, cw, ch = x * W + g * (x > 0), y * H + g * (y > 0), w * W - g * ((x > 0) + (x + w < 0.999)), h * H - g * ((y > 0) + (y + h < 0.999))
        into(ed, c, (cx0, cy0, cw, ch), focus[i] if focus and i < len(focus) else (0.5, 0.5))
        pip = type.startswith("pip") and i > 0
        c.radius = radius or (24 * min(W, H) / 1080 if pip else 0)
        if border or pip:
            from ..core.model import Border

            c.border = Border(width=border or 4 * min(W, H) / 1080, color=border_color)
        if (shadow or pip) and not any(e.type == "drop_shadow" for e in c.effects):
            from ..core.model import Effect

            c.effects.append(Effect(type="drop_shadow"))
        ed.touched.append(c.id)
        out.append({"clip": c.id, "cell": [round(q) for q in (cx0, cy0, cw, ch)]})
    return {"layout": out}


@op("structure")
def set_asset(
    ed: Ed, asset: str, color_space: str | None = None, fps: float | None = None, alpha: Literal["auto", "straight", "premultiplied", "ignore"] | None = None, pixel_aspect: float | None = None,
    name: str | None = None, tags: list[str] | None = None, note: str | None = None, licence: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Say how to read a media file. color_space: slog3, vlog, logc3, logc4, clog3, applelog, flog2, dlog, hlg, pq, rec709, rec2020, p3, auto.
    fps: play every frame at this rate (120 fps footage at 24 = true slow motion; 0 = as recorded), also for clips already placed.
    alpha: premultiplied cures dark or bright edges around cut-outs, ignore drops the transparency. pixel_aspect: 1.333 for footage that
    looks squeezed. Also name, tags, note, licence."""
    from ..media.probe import probe
    from ..render.compositor import SPACES
    from .clips import speed

    a = ed.asset(asset)
    if color_space is not None:
        if color_space not in SPACES:
            raise UserError(f"Unknown colour space {color_space!r}", f"Use {', '.join(SPACES)}")
        a.color = {} if color_space == "auto" else {"space": color_space}
    out: dict[str, Any] = {}
    if fps is not None:
        if a.kind != "video" or not a.fps:
            raise UserError(f"{a.name} is not a video")
        if fps and not 1 <= fps <= 1000:
            raise UserError("fps must be between 1 and 1000, or 0 for as recorded")
        was = a.interpret.get("fps", a.fps) / a.fps
        a.interpret = {k: v for k, v in a.interpret.items() if k != "fps"} | ({"fps": fps} if fps else {})
        now = (fps or a.fps) / a.fps
        mine = [c for t in ed.seq.tracks for c in t.clips if c.asset == a.id and c.retime.ramp is None and c.retime.remap is None and c.retime.freeze is None]
        for c in mine:
            speed(ed, c.id, speed=c.retime.speed * now / was, keep_pitch=False)
        out |= {"plays_at": fps or a.fps, "length": round(a.duration / now, 2), **({"clips_changed": [c.id for c in mine]} if mine else {})}
    if alpha is not None:
        if a.kind not in ("video", "image"):
            raise UserError(f"{a.name} has no picture")
        a.interpret = {k: v for k, v in a.interpret.items() if k != "alpha"} | ({} if alpha == "auto" else {"alpha": alpha})
        a.has_alpha = False if alpha == "ignore" else probe(a.path).has_alpha
        if alpha in ("straight", "premultiplied") and not a.has_alpha:
            ed.warn(f"{a.name} has no transparency, so this changes nothing")
    if pixel_aspect is not None:
        if a.kind != "video" or not 0.2 <= pixel_aspect <= 5:
            raise UserError("pixel_aspect needs a video and a value between 0.2 and 5")
        raw = probe(a.path)
        k = pixel_aspect / float(raw.info.get("sar") or 1)
        side = raw.rotation in (90, 270)
        a.width, a.height = (raw.width, round(raw.height * k)) if side else (round(raw.width * k), raw.height)
        a.info = {**a.info, "sar": pixel_aspect}
        a.interpret = {**a.interpret, "pixel_aspect": pixel_aspect}
        out["size"] = f"{a.width}x{a.height}"
    for k, v in (("name", name), ("tags", tags), ("note", note), ("licence", licence)):
        if v is not None:
            setattr(a, k, v)
    return {"asset": a.id, "color": a.color or "auto", **({"read_as": a.interpret} if a.interpret else {}), **out}


@op("structure")
def remove_asset(ed: Ed, asset: str) -> dict[str, Any]:
    """Take an unused file out of the project (the file itself is not deleted)."""
    a = ed.asset(asset)
    used = [c.id for s in ed.doc.sequences.values() for t in s.tracks for c in t.clips if a.id in c.files()]
    if used:
        raise UserError(f"{a.id} is used by {', '.join(used[:6])}")
    for q in [q for q in ed.doc.assets.values() if q.id != a.id]:  # covers must not go with the file they were found in
        if (d := doubt(ed.doc, q)) and a.id in {d[0].id, *(p.id for p in alike(ed.doc, d[0]))}:
            raise UserError(f"{a.id} is still needed: {refusal(q, d[0])}", way_out(q, *d))
        if a.id in (q.derived_from, q.take_of) or a.id in {p.id for p in alike(ed.doc, q)}:
            q.covers = covers_for(ed.doc, q)
            q.private = q.private or dict(a.private)
    del ed.doc.assets[a.id]
    return {"removed": a.id}
