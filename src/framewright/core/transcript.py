"""Transcripts live beside the project, per asset. Timeline words are derived from them through each clip's time map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import UserError
from .model import Project, Sequence, Word
from .paths import projects_dir
from .retime import clip_time, is_plain

_cache: dict[tuple[str, float], dict[str, Any]] = {}


def folder(doc: Project) -> Path:
    return projects_dir() / doc.id / "transcripts"


def path_for(doc: Project, asset_id: str, lang: str | None = None) -> Path:
    return folder(doc) / (f"{asset_id}.{lang}.json" if lang else f"{asset_id}.json")


def load(doc: Project, asset_id: str, lang: str | None = None) -> dict[str, Any] | None:
    f = path_for(doc, asset_id, lang)
    if not f.exists():
        return None
    key = (str(f), f.stat().st_mtime)
    if key not in _cache:
        for k in [k for k in _cache if k[0] == key[0]]:
            del _cache[k]
        _cache[key] = json.loads(f.read_text())
    return _cache[key]


def save(doc: Project, asset_id: str, data: dict[str, Any], lang: str | None = None) -> Path:
    f = path_for(doc, asset_id, lang)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, ensure_ascii=False))
    return f


def stamp(doc: Project) -> list[list[Any]]:
    d = folder(doc)
    return sorted([p.name, p.stat().st_mtime] for p in d.glob("*.json")) if d.exists() else []


def timeline_words(doc: Project, seq: Sequence, tracks: list[str] | None = None, lang: str | None = None, depth: int = 0) -> list[Word]:
    """Every spoken word heard on the timeline, in sequence time."""
    return [w for w, _ in carried_words(doc, seq, tracks, lang, depth)]


def carried_words(doc: Project, seq: Sequence, tracks: list[str] | None = None, lang: str | None = None, depth: int = 0) -> list[tuple[Word, str]]:
    """The same, each word with the id of the clip it is heard from."""
    out: list[tuple[Word, str]] = []
    solo = any(t.solo for t in seq.tracks)
    for tr in seq.tracks:
        if tr.muted or (solo and not tr.solo) or (tracks and tr.id not in tracks and tr.name not in tracks):
            continue
        for c in tr.clips:
            if not c.enabled or c.audio.mute:
                continue
            if c.kind == "sequence" and depth < 6:
                sub = doc.seq(c.sequence)
                for w in timeline_words(doc, sub, None, lang, depth + 1):
                    a, b = clip_time(c, w.t0), clip_time(c, w.t1)
                    if a is not None and b is not None:
                        out.append((w.model_copy(update={"t0": round(c.start + a, 3), "t1": round(c.start + b, 3)}), c.id))
                continue
            if c.kind not in ("video", "audio") or not c.asset:
                continue
            tx = load(doc, c.asset, lang) or (load(doc, c.asset) if lang is None else None)
            if not tx:
                continue
            lo, hi = c.src_in, None
            plain = is_plain(c.retime)
            if plain:
                lo, hi = c.src_in - c.audio.lead, c.src_in + c.duration + c.audio.tail
            for w in tx["words"]:
                a0, a1 = w["t0"], w["t1"]
                mid = (a0 + a1) / 2
                if plain:
                    if mid < lo or (hi is not None and mid > hi):
                        continue
                    t0, t1 = c.start + max(a0, lo) - c.src_in, c.start + min(a1, hi or a1) - c.src_in
                else:
                    m = clip_time(c, mid)
                    if m is None:
                        continue
                    p, q = clip_time(c, a0), clip_time(c, a1)
                    p, q = m if p is None else p, m if q is None else q
                    t0, t1 = c.start + min(p, q), c.start + max(p, q)
                out.append((Word(t0=round(t0, 3), t1=round(max(t1, t0 + 0.02), 3), text=w["text"], speaker=w.get("speaker"), emph=bool(w.get("emph")), emoji=w.get("emoji")), c.id))
    out.sort(key=lambda q: q[0].t0)
    return out


def missing(doc: Project, seq: Sequence) -> list[str]:
    """Assets with sound on the timeline that have no transcript."""
    ids = []
    for tr in seq.tracks:
        for c in tr.clips:
            if c.enabled and not c.audio.mute and not tr.muted and c.asset and c.kind == "video" and doc.asset(c.asset).has_audio and not path_for(doc, c.asset).exists() and c.asset not in ids:
                ids.append(c.asset)
    return ids


def text_lines(words: list[Word] | list[dict[str, Any]], every: float = 6.0, gap: float = 0.7) -> list[dict[str, Any]]:
    """Group words into readable lines for an agent."""
    ws = [w if isinstance(w, dict) else w.model_dump() for w in words]
    lines: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for w in ws:
        if cur and (w["t0"] - cur[-1]["t1"] > gap or w["t1"] - cur[0]["t0"] > every * 1.6 or (w.get("speaker") != cur[-1].get("speaker")) or (cur[-1]["text"][-1:] in ".?!" and w["t1"] - cur[0]["t0"] > every * 0.4)):
            lines.append(_line(cur))
            cur = []
        cur.append(w)
    if cur:
        lines.append(_line(cur))
    return lines


def _line(ws: list[dict[str, Any]]) -> dict[str, Any]:
    d = {"t0": round(ws[0]["t0"], 2), "t1": round(ws[-1]["t1"], 2), "text": " ".join(w["text"] for w in ws)}
    if ws[0].get("speaker"):
        d["speaker"] = ws[0]["speaker"]
    return d


def find_phrase(words: list[Any], phrase: str, nth: int = 1) -> tuple[int, int]:
    """Index range [i, j) of a phrase, ignoring case and punctuation."""
    import re
    import unicodedata

    def norm(s: str) -> str:
        s = unicodedata.normalize("NFKD", s.lower())
        return re.sub(r"[^\w']", "", "".join(ch for ch in s if not unicodedata.combining(ch)))

    want = [norm(x) for x in phrase.split() if norm(x)]
    have = [norm(w["text"] if isinstance(w, dict) else w.text) for w in words]
    if not want:
        raise UserError("Empty phrase")
    seen = 0
    for i in range(len(have) - len(want) + 1):
        if have[i : i + len(want)] == want:
            seen += 1
            if seen == nth:
                return i, i + len(want)
    raise UserError(f"The words {phrase!r} are not in the transcript" + (f" {nth} times" if nth > 1 else ""), "Read the exact wording with transcript_get.")
