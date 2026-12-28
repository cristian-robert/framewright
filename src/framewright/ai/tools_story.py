"""Story tools: finding the moments of a long recording that work on their own."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..audio.source import SR, as_float, load
from ..core.errors import UserError
from ..core.model import Asset
from ..core.timecode import fmt
from . import _story_pick as sp
from ._speech_text import plain
from ._story_text import Lang, sentences
from .registry import Job, P, Result, tool

REACTIONS = ("laughter", "applause", "cheering")


def level_of(asset: Asset) -> np.ndarray:
    x = load(asset)
    hop = int(SR * sp.HOP)
    out = []
    for i in range(0, len(x), hop * 30000):
        m = as_float(x[i : i + hop * 30000]).mean(1)
        k = len(m) // hop
        out.append(10 * np.log10((m[: k * hop].reshape(k, hop) ** 2).mean(1) + 1e-10))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


@tool("find_highlights", "video,audio", "Rank the moments of a long recording that work as stand-alone shorts, with reasons", {
    "count": P(5, 1, 30, "How many moments"),
    "min_length": P(15.0, 2, 600, "Shortest moment", "s"),
    "max_length": P(60.0, 5, 1800, "Longest moment", "s"),
    "query": P(None, desc="Only moments about this: words the speakers use, any of them counts, e.g. 'salary, money, raise'"),
    "start": P(None, desc="Search from here, in source seconds"), "end": P(None, desc="Search up to here"),
}, returns="moments, best first: start, end, score and its parts, why, what to watch out for, first line, suggested title", category="story")  # fmt: skip
def find_highlights(job: Job, asset: Asset, p: dict[str, Any]) -> Result:
    tx = job.transcript
    if not tx or not tx.get("words"):
        raise UserError(f"{asset.name} has no transcript, and moments are chosen by what is said", f"Run media_transcribe(assets=['{asset.id}']) first; with diarize=true it also sees who answers whom." if not tx else "Its transcript is empty: there is no speech in it. For footage without talk use media_tool describe_shots or best_frames.")
    shortest, longest, count = float(p["min_length"]), float(p["max_length"]), int(p["count"])
    if longest < shortest:
        raise UserError(f"max_length ({longest:g} s) is shorter than min_length ({shortest:g} s)")
    lo, hi = float(p["start"] or 0), float(p["end"]) if p["end"] is not None else float("inf")
    words = [w for w in tx["words"] if w["t0"] >= lo and w["t1"] <= hi]
    if not words:
        raise UserError(f"No words between {lo:g} and {hi:g} s", f"The speech runs from {tx['words'][0]['t0']:.1f} to {tx['words'][-1]['t1']:.1f} s.")
    lang = Lang(tx.get("lang"))
    job.progress(0.05, "listening")
    level = level_of(asset)
    sounds, shots = job.analysis.get("classify_sounds"), job.analysis.get("scene_detect")
    asked = p["query"] if isinstance(p["query"], list) else str(p["query"] or "").replace(",", " ").split()
    query = list(dict.fromkeys(q for w in asked for q in plain(str(w)).split() if q not in lang.common))
    r = sp.Recording(
        words, sentences(words, min(20.0, longest * 0.5)), lang, max(asset.duration, words[-1]["t1"]), level,
        [q for q in sounds["ranges"] if q["sound"] in REACTIONS] if sounds else None, shots["cuts"] if shots else None, query,
    )  # fmt: skip
    if query and not any(r.hits):
        raise UserError(f"None of the words {', '.join(query)} is said in {asset.name}", "The search follows spoken words, not meaning: read transcript_get and use words from it, or leave query out.")
    picks, found = sp.pick(r, count, shortest, longest, lambda f: job.progress(0.1 + 0.85 * f, "weighing moments"))
    if not picks:
        talk = words[-1]["t1"] - words[0]["t0"]
        raise UserError(f"No stretch of speech between {shortest:g} and {longest:g} s" + (" is about that" if query else " starts and ends at a sentence"), f"The speech lasts {talk:.0f} s in all. " + ("Lower min_length." if talk < shortest * 1.5 else "Widen min_length and max_length."))
    out = []
    for n, m in enumerate(picks, 1):
        a, b = sp.edges(r, m)
        first = r.said[m.i]
        out.append({
            "rank": n, "start": a, "end": b, "seconds": round(b - a, 1), "score": round(m.score), "title": sp.title(r, m), "first_line": sp.short(first.text, 140), "last_line": sp.short(r.said[m.j - 1].text, 100),
            "why": m.why[:6], **({"watch": m.watch[:4]} if m.watch else {}), "parts": m.parts,
        })  # fmt: skip
    data: dict[str, Any] = {"moments": out, "weighed": len(found), "parts_mean": {k: v for k, v in sp.MEANING.items() if any(k in m["parts"] for m in out)}}
    if len(out) < count:
        data["note"] = f"Only {len(out)} moments fit without sharing material."
    better = []
    if sounds is None:
        better.append("classify_sounds (laughter and applause)")
    if r.speakers == 0:
        better.append("diarize (who answers whom)")
    if better:
        data["not_considered"] = "Run these media tools first to weigh them too: " + ", ".join(better)
    if not lang.known:
        data["language"] = f"No word lists for {lang.code or 'this language'}: strong words and sentences that lean on earlier ones were not judged, so read the first lines with care."
    side = {"moments": [{**m, "text": " ".join(s.text for s in r.said[q.i : q.j])} for m, q in zip(out, picks)], "others": [{"start": r.said[m.i].t0, "end": r.said[m.j - 1].t1, "score": round(m.score, 1), "first_line": sp.short(r.said[m.i].text, 90)} for m in found[:60]]}
    top = out[0]
    return Result(data=data, sidecar=side, use=f'The score only sorts; read the text (transcript_get start/end) and choose. Then {{"op":"add","asset":"{asset.id}","src_in":{top["start"]},"src_out":{top["end"]}}} (about {fmt(top["start"])}), one sequence per short.')
