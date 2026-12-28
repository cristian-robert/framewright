"""What is said in a recording goes along when a copy of that recording takes its place, and captions that lose their words say so."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Asset, Word
from ..core.timecode import fmt
from .registry import Ed

LOW = 12  # samples averaged into one: 4 kHz is enough to know a recording again, and what a codec takes away lies above


def same_sound(a: Asset, b: Asset) -> bool:
    """Whether two files carry the same recording at the same times, whatever codec and level they have."""
    from ..audio.source import SR, as_float, load

    try:
        x, y = load(a), load(b)
    except UserError:
        return False
    n = min(len(x), len(y))
    size, reach = min(n, SR * 2) // LOW * LOW, SR // 20 // LOW  # a codec may add up to 50 ms at the start
    if size < SR // 2:
        return False

    def low(z: np.ndarray, i: int) -> np.ndarray:
        q = as_float(z[i : i + size]).mean(1).reshape(-1, LOW).mean(1)
        return q - q.mean()

    seen = []
    for i in np.linspace(0, n - size, 8).astype(int):
        u, v = low(x, i), low(y, i)
        if np.abs(u).max() < 1e-3 and np.abs(v).max() < 1e-3:
            continue  # silence in both says nothing
        both = np.fft.irfft(np.fft.rfft(u, 2 * len(u)) * np.conj(np.fft.rfft(v, 2 * len(v))))
        near = np.concatenate([both[: reach + 1], both[-reach:]])
        seen.append(float(near.max()) / (float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-9))
    return bool(seen) and float(np.median(seen)) > 0.8


def same_recording(ed: Ed, old: Asset, new: Asset) -> bool:
    """A processed copy: of the same length, made here from the same source, or with the same sound."""
    from .clips import _origin

    if old.id == new.id or not old.duration or abs(old.duration - new.duration) > 0.1:
        return False
    return new.has_audio and (_origin(ed, old) == _origin(ed, new) or same_sound(old, new))


def _sum(d: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps({k: v for k, v in d.items() if k != "copied"}, sort_keys=True).encode()).hexdigest()


def _stale(source: Path, copy: Path) -> bool:
    """Words that were copied once, not touched since, and are not what the source says now: the copy was undone and the source corrected."""
    try:
        was, now = json.loads(copy.read_text()), json.loads(source.read_text())
    except ValueError:
        return False
    return was.get("copied") == _sum(was) and _sum(now) != was["copied"]


def carry_words(ed: Ed, olds: set[str], new: Asset) -> str | None:
    """Give a copy the transcripts, translations and motion tracks of the recording it replaces. What it has already stays."""
    said = None
    for old in (ed.doc.assets[i] for i in sorted(olds) if i in ed.doc.assets and i != new.id):
        files = sorted(tx.folder(ed.doc).glob(f"{old.id}.*json"))
        pairs = [(f, f.with_name(new.id + f.name[len(old.id) :])) for f in files]
        todo = [(f, to) for f, to in pairs if not to.exists() or _stale(f, to)]
        same = same_recording(ed, old, new)
        if same:
            new.info["copy_of"] = old.id
        tracks = [t for t in ed.doc.tracks_data.values() if old.id in (t.get("asset"), *t.get("copies", [])) and new.id not in t.get("copies", [])]
        if not same:
            continue
        for f, to in todo:
            new_one = not to.exists()
            d = json.loads(f.read_text())
            to.write_text(json.dumps({**d, "copied": _sum(d)}, ensure_ascii=False))
            if new_one:
                ed.made.append(to)
        for t in tracks:
            t["copies"] = [*t.get("copies", []), new.id]
        if todo:
            said = f"carried over from {old.name}, with corrections: it is the same recording"
    return said


def captioned(ed: Ed) -> dict[str, list[Word]]:
    """The words of every caption clip that follows the speech."""
    from ..library.captions import words_for

    return {c.id: words_for(ed.doc, ed.seq, c) for t in ed.seq.tracks for c in t.clips if c.kind == "captions" and c.enabled and c.captions and c.captions.source == "timeline"}


def silent_captions(ed: Ed, was: dict[str, list[Word]], new: Asset) -> None:
    """Say which captions show nothing any more, or show nothing for a while, because nobody has written down what the new file says."""
    if new.duration and tx.path_for(ed.doc, new.id).exists():
        return
    now = captioned(ed)
    how = f"Run media_transcribe(assets=['{new.id}'])" if new.has_audio else f"{new.name} has no sound"
    for i, before in was.items():
        if not before or i not in now:
            continue
        after = now[i]
        if not after:
            ed.warn(f"Captions {i} are empty now: {new.name} has no transcript. {how}, or take the captions out")
            continue
        times = {round(w.t0, 1) for w in after}
        lost = [w for w in before if round(w.t0, 1) not in times]
        if lost:
            ed.warn(f"Captions {i} have no words from {fmt(lost[0].t0)} to {fmt(lost[-1].t1)} any more: {new.name} has no transcript. {how}")
