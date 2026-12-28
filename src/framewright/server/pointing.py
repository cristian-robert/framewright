"""What the person points at in the viewer: the clip, moment or place they have in front of them, and the notes they leave there for the agent."""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import secrets
import time
from typing import Any

import cv2
import numpy as np

from ..core.errors import UserError
from ..core.model import Clip, Project, Sequence
from ..core.store import ProjectStore
from ..core.timecode import fmt
from . import describe as ds

LONGEST = 2000  # characters of one note
FRESH = 1800  # seconds after which "what the person looks at" is no longer now


def _file(st: ProjectStore) -> Any:
    return st.folder / "pointing.json"


def load(st: ProjectStore) -> dict[str, Any]:
    f = _file(st)
    d = json.loads(f.read_text()) if f.exists() else {}
    return {"now": d.get("now"), "notes": d.get("notes", [])}


def _save(st: ProjectStore, d: dict[str, Any]) -> None:
    f = _file(st)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    os.replace(tmp, f)


def _stamp() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _spot(st: ProjectStore, d: dict[str, Any]) -> dict[str, Any]:
    """Sequence, time, clip and point as the viewer sends them, checked."""
    seq = st.doc.seq(str(d["sequence"]) if d.get("sequence") else None)
    t = max(0.0, min(float(d.get("t") or 0), max(0.0, seq.end())))
    out: dict[str, Any] = {"sequence": seq.id, "t": round(t, 3)}
    if d.get("clip"):
        hit = seq.find(str(d["clip"]))
        if hit:
            out["clip"], out["in_clip"] = hit[1].id, round(t - hit[1].start, 3)
    p = d.get("point")
    if p is not None:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(q, (int, float)) and 0 <= q <= 1 for q in p)):
            raise UserError("point is [x, y], each 0..1 of the picture")
        out["point"] = [round(float(p[0]), 4), round(float(p[1]), 4)]
    return out


def look(st: ProjectStore, d: dict[str, Any]) -> dict[str, Any]:
    """Remember what the person has selected or stopped at."""
    with st.lock:
        all_ = load(st)
        all_["now"] = {**_spot(st, d), "at": _stamp()}
        _save(st, all_)
        return all_["now"]


def add(st: ProjectStore, d: dict[str, Any]) -> dict[str, Any]:
    text = str(d.get("text") or "").strip()
    if not text:
        raise UserError("The note is empty")
    if len(text) > LONGEST:
        raise UserError(f"The note has {len(text)} characters; {LONGEST} fit")
    with st.lock:
        all_ = load(st)
        n = {"id": f"n_{secrets.token_hex(2)}", "text": text, **_spot(st, d), "at": _stamp(), "state": "open"}
        all_["notes"].append(n)
        _save(st, all_)
        return n


def change(st: ProjectStore, nid: str, state: str | None = None, reply: str | None = None, text: str | None = None) -> dict[str, Any]:
    with st.lock:
        all_ = load(st)
        n = next((q for q in all_["notes"] if q["id"] == nid), None)
        if n is None:
            raise UserError(f"No note {nid!r}", f"Notes: {', '.join(q['id'] for q in all_['notes'] if q['state'] == 'open') or 'none open'}")
        if state is not None:
            if state not in ("open", "done"):
                raise UserError("state is open or done")
            n["state"] = state
            n["closed"] = _stamp() if state == "done" else None
        if reply is not None:
            n["reply"] = reply.strip()[:LONGEST]
        if text is not None and text.strip():
            n["text"] = text.strip()[:LONGEST]
        _save(st, all_)
        return n


def remove(st: ProjectStore, nid: str) -> None:
    with st.lock:
        all_ = load(st)
        all_["notes"] = [q for q in all_["notes"] if q["id"] != nid]
        _save(st, all_)


# --------------------------------------------------------------------------- which clip lies there


def under(eng: Any, doc: Project, seq: Sequence, t: float, x: float, y: float) -> list[Clip]:
    """The clips at a point of the picture, the topmost first: footage where it shows, texts and drawings also in the gaps between their letters."""
    out: list[Clip] = []
    for tr in reversed(seq.tracks):
        if tr.type != "video" or tr.hidden:
            continue
        for c in tr.clips:
            if not c.enabled or not c.start <= t < c.end or c.kind in ("null", "adjustment"):
                continue
            a = eng.frames(doc, seq.id, [t], 360, {c.id}, transparent=True)[0][..., 3]
            h, w = a.shape
            px, py = min(w - 1, int(x * w)), min(h - 1, int(y * h))
            on = a > 24
            if c.kind in ("text", "captions", "chart", "svg"):
                ys, xs = np.nonzero(on)
                hit = len(ys) > 0 and ys.min() - 7 <= py <= ys.max() + 7 and xs.min() - 9 <= px <= xs.max() + 9
            else:
                hit = bool(cv2.dilate(on.astype(np.uint8), np.ones((9, 9), np.uint8))[py, px]) if c.kind in ("shape", "html") else bool(on[py, px])
            if hit:
                out.append(c)
    return out


# --------------------------------------------------------------------------- for the agent


def _name(c: Clip, doc: Project) -> str:
    if c.text and c.text.text.strip():
        return f'text "{c.text.text.splitlines()[0][:50]}"'
    if c.chart:
        return f'chart "{c.chart.title or c.name}"'
    a = doc.assets.get(c.asset or "")
    return f'{c.kind} "{c.name or (a.name if a else c.kind)}"'


def _explain(st: ProjectStore, d: dict[str, Any]) -> dict[str, Any]:
    """A spot in words an agent can act on."""
    doc = st.doc
    s = doc.sequences.get(d["sequence"])
    if s is None:
        return {"sequence": f"{d['sequence']} (no longer there)", "time": d["t"]}
    out: dict[str, Any] = {"sequence": s.id, "time": d["t"], "timecode": fmt(d["t"])}
    if d.get("clip"):
        hit = s.find(d["clip"])
        if hit:
            c = hit[1]
            out |= {"clip": c.id, "clip_is": _name(c, doc), "track": hit[0].id, "line": ds.clip_line(doc, c)}
            now = round(c.start + d.get("in_clip", 0), 3)
            if abs(now - d["t"]) > 0.02 and c.start <= now < c.end:
                out["time_now"] = now  # the clip was moved since
        else:
            out["clip"] = f"{d['clip']} (removed since)"
    if d.get("point"):
        out["point"] = [round(d["point"][0] * s.width), round(d["point"][1] * s.height)]
        out["point_share"] = d["point"]
    return out


def _age(at: str) -> float:
    return time.time() - dt.datetime.fromisoformat(at).timestamp()


def _ago(s: float) -> str:
    return "just now" if s < 20 else f"{s:.0f} s ago" if s < 100 else f"{s / 60:.0f} min ago" if s < 5400 else f"{s / 3600:.0f} h ago" if s < 129600 else f"{s / 86400:.0f} days ago"


def picture(eng: Any, st: ProjectStore, d: dict[str, Any]) -> np.ndarray | None:
    """The frame the person was looking at, with a ring where they pointed."""
    s = st.doc.sequences.get(d["sequence"])
    if s is None or s.end() <= 0:
        return None
    a = np.ascontiguousarray(eng.frames(st.doc, s.id, [d["t"]], 640 if s.width >= s.height else 420)[0][..., :3])
    if p := d.get("point"):
        c = round(p[0] * a.shape[1]), round(p[1] * a.shape[0])
        cv2.circle(a, c, 17, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.circle(a, c, 17, (255, 214, 10), 3, cv2.LINE_AA)
    return a


def report(eng: Any, st: ProjectStore, pictures: bool = True) -> tuple[dict[str, Any], list[np.ndarray]]:
    """What the person points at now and their open notes, with up to three frames."""
    d = load(st)
    out: dict[str, Any] = {}
    shots: list[dict[str, Any]] = []
    now = d["now"]
    if now and _age(now["at"]) < FRESH:
        out["pointing_at"] = {**_explain(st, now), "when": _ago(_age(now["at"]))}
        shots.append(now)
    notes = [n for n in d["notes"] if n["state"] == "open"]
    out["notes"] = [{"id": n["id"], "note": n["text"], **_explain(st, n), "written": _ago(_age(n["at"])), **({"your_reply": n["reply"]} if n.get("reply") else {})} for n in notes]
    if done := len(d["notes"]) - len(notes):
        out["done"] = done
    if notes:
        out["next"] = 'fix it, then viewer(project, done=["<id>"], reply="what you changed")'
        shots = [*notes[-3:]] if len(notes) >= 3 or not shots else [*notes[-2:], shots[0]]
    ims = []
    seen: list[tuple[Any, ...]] = []
    for q in shots if pictures else []:
        k = (q["sequence"], round(q["t"], 1), tuple(q.get("point") or ()))
        if k in seen:
            continue
        seen.append(k)
        if (a := picture(eng, st, q)) is not None:
            ims.append(a)
            out.setdefault("pictures", []).append(f"{q.get('id', 'pointing_at')} at {fmt(q['t'])}")
    return out, ims


def waiting(st: ProjectStore) -> int:
    return sum(n["state"] == "open" for n in load(st)["notes"])


# --------------------------------------------------------------------------- what changed last


_last: dict[tuple[str, int], dict[str, Any] | None] = {}


def last_change(st: ProjectStore) -> dict[str, Any] | None:
    """The latest edit, clip by clip, so that the viewer can show it also after a reload."""
    key = (st.doc.id, st.rev)
    if key in _last:
        return _last[key]
    h = st.history(1)
    out = None
    f = st.hist / h[-1]["file"] if h else None
    if f is not None and f.exists():
        before = Project.model_validate_json(gzip.decompress(f.read_bytes())).model_dump(mode="json")
        olds = {(s, c["id"]): c for s, q in before["sequences"].items() for t in q["tracks"] for c in t["clips"]}
        seqs: dict[str, Any] = {}
        for s in st.doc.sequences.values():
            here = {"added": [], "changed": {}, "removed": 0}
            ids = set()
            for t in s.tracks:
                for c in t.clips:
                    ids.add(c.id)
                    new, old = c.model_dump(mode="json"), olds.get((s.id, c.id))
                    if old is None:
                        here["added"].append(c.id)
                    elif new != old:
                        here["changed"][c.id] = [k for k in new if old.get(k) != new[k]]
            here["removed"] = sum(1 for (q, cid) in olds if q == s.id and cid not in ids)
            if here["added"] or here["changed"] or here["removed"]:
                seqs[s.id] = here
        out = {"label": h[-1]["label"], "at": h[-1]["at"], "sequences": seqs}
    _last.clear()
    _last[key] = out
    return out
