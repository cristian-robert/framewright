"""Compact text views of a project, written for a model to read."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from ..core.model import Asset, Clip, Project, Sequence
from ..core.retime import source_span
from ..core.timecode import fmt


def short(v: Any) -> str:
    if isinstance(v, dict) and "kf" in v:
        ks = v["kf"]
        s = " ".join(f"{k['t']:g}s:{_num(k['v'])}" for k in ks[:4]) + (f" +{len(ks) - 4}" if len(ks) > 4 else "")
        return f"<{s}>"
    if isinstance(v, dict) and "expr" in v:
        return f"expr({v['expr']})"
    return _num(v)


def _num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "[" + ",".join(_num(x) for x in v) + "]"
    return str(v)


def clip_line(doc: Project, c: Clip) -> str:
    out = [f"{c.id}", f"{c.start:.2f}-{c.end:.2f}", c.kind]
    if c.asset:
        a = doc.assets.get(c.asset)
        out.append(f"{a.name if a else '?'}({c.asset})")
        if c.kind in ("video", "audio"):
            out.append(f"src {c.src_in:.2f}-{c.src_in + source_span(c):.2f}")
    if c.sequence:
        out.append(f"nested {c.sequence}")
    r = c.retime
    if r.ramp:
        out.append("speed ramp")
    elif r.speed != 1:
        out.append(f"x{r.speed:g}")
    if r.reverse:
        out.append("reversed")
    if r.freeze is not None:
        out.append(f"frozen@{r.freeze:.2f}")
    if r.loop:
        out.append("loop")
    if c.text:
        t = c.text.text.replace("\n", "/")
        out.append(f'"{t[:60]}{"..." if len(t) > 60 else ""}" {c.text.font} {short(c.text.size)}px')
    if c.captions:
        out.append(f"style={c.captions.style} source={c.captions.source}")
    if c.shape:
        out.append(c.shape.shape)
    if c.slide:
        q = c.slide
        out.append(f'{q.layout} "{(q.heading or q.text or q.number)[:50]}"' + (f" {len(q.items)} items" if q.items else ""))
    if c.compare:
        q = c.compare
        out.append(f"{q.style} {'at ' + short(q.position) if q.position is not None else q.motion}: " + " | ".join(f"{doc.assets[x.asset].name if x.asset in doc.assets else '?'}({x.asset}) from {x.src_in:.2f}" + (f' "{x.label}"' if x.label else "") for x in (q.before, q.after)) + (" aligned" if q.warp else ""))
    if c.chart:
        k = c.chart
        out.append(f'{k.type} "{k.title}" {len(k.rows)} rows of {", ".join(k.columns[1:])}' + (f" from {k.file['path']}" if k.file else ""))
    if c.generator:
        out.append(c.generator.type)
    if c.name and not c.asset:
        out.append(f"({c.name})")
    tf = c.transform
    for k, dv in (("x", "50%"), ("y", "50%"), ("scale", 1.0), ("rotation", 0.0)):
        v = getattr(tf, k)
        if v != dv:
            out.append(f"{k}={short(v)}")
    if c.fit != "contain" and c.kind in ("video", "image"):
        out.append(f"fit={c.fit}")
    if c.device:
        out.append(f"in a {c.device.type}" + (f" ({c.device.address})" if c.device.address else ""))
    if c.view and c.view.zoom != 1.0:
        out.append(f"zoom inside={short(c.view.zoom)}")
    if c.shot:
        out.append(f"shot={c.shot}")
    if c.beside:
        out.append(f"beside={c.beside}")
    if c.opacity != 1.0:
        out.append(f"opacity={short(c.opacity)}")
    if c.blend != "normal":
        out.append(f"blend={c.blend}")
    if c.effects:
        out.append("fx=" + ",".join(e.type + ("" if e.enabled else "(off)") for e in c.effects))
    if c.masks:
        out.append("masks=" + ",".join(m.type for m in c.masks))
    if c.matte:
        out.append(f"matte={c.matte.clip or c.matte.asset}")
    for s in ("in", "out", "loop"):
        a2 = getattr(c, f"anim_{s}")
        if a2:
            out.append(f"{s}:{a2.type}")
    if c.transition_in:
        out.append(f"trans_in={c.transition_in.type}/{c.transition_in.duration:g}s")
    if c.transition_out:
        out.append(f"trans_out={c.transition_out.type}/{c.transition_out.duration:g}s")
    au = c.audio
    if au.mute:
        out.append("muted")
    if au.gain_db:
        out.append(f"gain={short(au.gain_db)}dB")
    if au.fx:
        out.append("afx=" + ",".join(e.type for e in au.fx))
    for k in ("fade_in", "fade_out", "lead", "tail"):
        if getattr(au, k):
            out.append(f"{k}={getattr(au, k):g}")
    if c.group:
        out.append(f"group={c.group}")
    if c.ties:
        out.append("tied:" + ",".join(f"{k}={t.at}" for k, t in c.ties.items()))
    if not c.enabled:
        out.append("DISABLED")
    return " ".join(out)


def sequence_text(doc: Project, seq: Sequence, clips: bool = True) -> str:
    head = f"{seq.id} \"{seq.name}\" {seq.width}x{seq.height} {seq.fps:g}fps length {fmt(seq.end())} ({seq.end():.2f}s) loudness {seq.loudness if seq.loudness is not None else 'as mixed'}"
    out = [head]
    if seq.camera:
        out.append("camera " + json.dumps(seq.camera.model_dump(exclude_defaults=True)))
    if seq.effects:
        out.append("picture fx: " + ", ".join(e.type for e in seq.effects))
    if seq.master_fx:
        out.append("master audio fx: " + ", ".join(e.type for e in seq.master_fx))
    for tr in reversed(seq.tracks):
        fl = [k for k in ("muted", "hidden", "solo", "locked", "pinned") if getattr(tr, k)]
        extra = [f"bus={tr.bus}"] if tr.bus else []
        if tr.duck:
            depth = f"to {tr.duck['target_db']:g}dB " if tr.duck.get("target_db") is not None else f"by {abs(tr.duck.get('amount_db') or 12):g}dB "
            extra.append(f"ducks {depth}under {','.join(tr.duck.get('under', []))}")
        if tr.gain_db:
            extra.append(f"gain={short(tr.gain_db)}dB")
        if tr.effects:
            extra.append("fx=" + ",".join(e.type for e in tr.effects))
        if tr.audio_fx:
            extra.append("afx=" + ",".join(e.type for e in tr.audio_fx))
        out.append(f"[{tr.id}] {tr.type} \"{tr.name}\" {len(tr.clips)} clips {' '.join(fl + extra)}".rstrip())
        if clips:
            show = tr.clips if len(tr.clips) <= 80 else tr.clips[:60]
            out += ["  " + clip_line(doc, c) for c in show]
            if len(show) < len(tr.clips):
                out.append(f"  ... {len(tr.clips) - len(show)} more; use from/to to look at a part")
    if seq.markers:
        out.append("markers: " + "; ".join(f"{fmt(m.t)} {m.name or m.kind}" for m in seq.markers[:30]) + (f" +{len(seq.markers) - 30}" if len(seq.markers) > 30 else ""))
    return "\n".join(out)


def asset_line(doc: Project, a: Asset) -> str:
    from ..core import transcript as tx

    bits = [a.id, a.kind, a.name]
    if a.width:
        bits.append(f"{a.width}x{a.height}")
    if a.duration:
        bits.append(f"{a.duration:.2f}s")
    if a.fps:
        bits.append(f"{a.fps:g}fps")
    if a.kind == "video":
        bits.append("sound" if a.has_audio else "silent")
    if a.has_alpha:
        bits.append("alpha")
    sp = (a.color or {}).get("space")
    if sp:
        bits.append(f"colour={sp}")
    if a.info.get("vfr"):
        bits.append("variable frame rate")
    if tx.path_for(doc, a.id).exists():
        bits.append("transcribed")
    if a.derived_from:
        bits.append(f"from {a.derived_from}")
    if a.tags:
        bits.append("#" + " #".join(a.tags))
    return " ".join(bits)


def _value(v: Any) -> str:
    """A value in a few characters."""
    if v is None:
        return "none"
    if isinstance(v, str):
        t = v.replace("\n", "/")
        return t if re.fullmatch(r"[#\w.%-]+", t) else f'"{t[:36]}{"..." if len(t) > 36 else ""}"'
    if isinstance(v, dict) and "kf" not in v and "expr" not in v:
        if "type" in v:
            return str(v["type"])
        return "{" + ", ".join(f"{k}: {_value(x)}" for k, x in list(v.items())[:3]) + (", ..." if len(v) > 3 else "") + "}"
    t = short(v)
    return t if len(t) <= 70 else t[:67] + "..."


def changed(a: Any, b: Any, path: str = "") -> list[str]:
    """"scale 1 -> 1.2" for everything that differs between two versions of a clip, track or sequence."""
    from ..ops.values import short_name

    if a == b:
        return []
    plain = lambda v: isinstance(v, dict) and "kf" not in v and "expr" not in v  # noqa: E731
    if plain(a) and plain(b) and a.get("type") == b.get("type"):
        return [x for k in dict.fromkeys([*b, *a]) for x in changed(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    if isinstance(a, list) and isinstance(b, list) and [*a, *b] and all(isinstance(q, dict) and "id" in q for q in [*a, *b]):
        old, new = {q["id"]: q for q in a}, {q["id"]: q for q in b}
        name = lambda q: q.get("type") or q.get("name") or q["id"]  # noqa: E731
        out = [f"{path} + {name(q)}" for i, q in new.items() if i not in old] + [f"{path} - {name(q)}" for i, q in old.items() if i not in new]
        out += [x for i, q in new.items() if i in old for x in changed(old[i], q, f"{path}.{name(q)}")]
        return out or [f"{path} in another order"]
    return [f"{short_name(path)} {_value(a)} -> {_value(b)}"]


def _tracks(x: dict[str, Any], y: dict[str, Any]) -> list[str]:
    old, new = ({t["id"]: {k: v for k, v in t.items() if k != "clips"} for t in q["tracks"]} for q in (x, y))
    out = []
    if add := [i for i in new if i not in old]:
        out.append(f"tracks added: {', '.join(add)}")
    if rem := [i for i in old if i not in new]:
        out.append(f"tracks removed: {', '.join(rem)}")
    out += [f"track {i}: {q}" for i in new if i in old for q in changed(old[i], new[i])]
    if not out and [*old] != [*new]:
        out.append(f"track order: {', '.join(new)}")
    return out


def diff(before: dict[str, Any], after: Project, only: str | None = None, names: bool = False) -> dict[str, Any]:
    """What an edit really changed, clip by clip, with old and new values. only: one sequence; names: clips are called by their names."""
    out: dict[str, Any] = {}
    new = after.model_dump(mode="json")
    olds = {c["id"]: (s, t["id"], c) for s, q in before["sequences"].items() if only in (None, s) for t in q["tracks"] for c in t["clips"]}
    news = {c["id"]: (s, t["id"], c) for s, q in new["sequences"].items() if only in (None, s) for t in q["tracks"] for c in t["clips"]}
    twice = {n for n, k in Counter(c["name"] for _, _, c in news.values()).items() if k > 1}
    call = lambda k: c["name"] if names and (c := (news.get(k) or olds[k])[2])["name"] and c["name"] not in twice else k  # noqa: E731
    add = [k for k in news if k not in olds]
    rem = [k for k in olds if k not in news]
    mod: dict[str, list[str]] = {}
    moved = []
    for k in news:
        if k not in olds or olds[k] == news[k]:
            continue
        a, b = olds[k][2], news[k][2]
        f = [x for x in b if a.get(x) != b[x]]
        if f == ["start"] and olds[k][1] == news[k][1]:
            moved.append(k)
            continue
        mod[k] = changed(a, b) + ([f"track {olds[k][1]} -> {news[k][1]}"] if olds[k][1] != news[k][1] else [])
    if add:
        out["added"] = [call(k) for k in add] if len(add) <= 40 else f"{len(add)} clips"
    if rem:
        out["removed"] = [call(k) for k in rem] if len(rem) <= 40 else f"{len(rem)} clips"
    if mod:
        most = 10 if len(mod) <= 4 else 4 if len(mod) <= 12 else 2
        out["changed"] = {call(k): [*v[:most], *([f"and {len(v) - most} more"] if len(v) > most else [])] for k, v in mod.items()} if len(mod) <= 40 else f"{len(mod)} clips"
    if moved:
        out["shifted"] = [f"{call(k)} {olds[k][2]['start']:g} -> {news[k][2]['start']:g}" for k in moved] if len(moved) <= 12 else f"{len(moved)} clips"
    other = [k for k in ("name", "active", "brand", "assets", "tracks_data") if before.get(k) != new.get(k)] if only is None else []
    for s in new["sequences"]:
        if only not in (None, s):
            continue
        if s not in before["sequences"]:
            other.append(f"sequence {s} added")
            continue
        x, y = before["sequences"][s], new["sequences"][s]
        if x == y:
            continue
        said = [q for k in y if k not in ("tracks", "own_rate") and x.get(k) != y[k] for q in changed(x.get(k), y[k], k)] + _tracks(x, y)
        other += [q if only else f"{s}: {q}" for q in said[:12]] + ([f"and {len(said) - 12} more"] if len(said) > 12 else [])
    if only is None:
        other += [f"sequence {s} removed" for s in before["sequences"] if s not in new["sequences"]]
    if other:
        out["other"] = other
    return out


def full_clip(c: Clip, whole: bool = False) -> dict[str, Any]:
    d = c.model_dump(mode="json", exclude_defaults=True)
    if not whole:
        for k in ("html", "generator", "shape"):
            for q, v in (d.get(k) or {}).items() if isinstance(d.get(k), dict) else ():
                if isinstance(v, str) and len(v) > 700:
                    d[k][q] = f"{v[:500]} ... [{len(v):,} characters; detail='json' shows all, op edit_html changes parts of it]"
    return {"id": c.id, "end": round(c.end, 3), **d}


