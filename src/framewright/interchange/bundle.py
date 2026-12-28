"""A whole project in one .zip: document, transcripts, analysis and the media it uses, relinked when opened elsewhere."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from .. import __version__
from ..core import timeline as tl
from ..core.errors import UserError
from ..core.model import Asset, Clip, Project, explain
from ..core.paths import cache_dir, ffmpeg, ffprobe
from ..core.private import quiet
from ..core.store import ProjectStore, slugify
from ..media.shown import PICTURES, Shown, alike, covers_for, doubts, file, on_disk, refusal, shown, way_out
from ..ops.private import READ, settings

FORMAT = 1
SAVING = 0.8  # a trimmed copy is only used when it is clearly smaller


def _strings(o: Any) -> list[str]:
    if isinstance(o, str):
        return [o]
    return [s for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else ()) for s in _strings(v)]


def _swap(o: Any, table: dict[str, str]) -> Any:
    if isinstance(o, str):
        return table.get(o, o)
    if isinstance(o, dict):
        return {k: _swap(v, table) for k, v in o.items()}
    return [_swap(v, table) for v in o] if isinstance(o, list) else o


def _keyframe_before(path: str, t: float) -> tuple[float, float] | None:
    """The last frame at or before t that a copied stream can start on: its time from the first frame, and from the start of the file."""
    r = subprocess.run(
        [ffprobe(), "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-read_intervals", f"{max(0.0, t - 30):.3f}%{t + 0.5:.3f}", "-show_entries", "frame=pts_time:stream=start_time:format=start_time", "-of", "json", path],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if r.returncode:
        return None
    d = json.loads(r.stdout or "{}")
    whole = float(d.get("format", {}).get("start_time") or 0)
    zero = float((d.get("streams") or [{}])[0].get("start_time") or whole)
    times = [float(f["pts_time"]) for f in d.get("frames", []) if f.get("pts_time") not in (None, "N/A")]
    k = max((x for x in times if x - zero <= t + 1e-4), default=None)
    return None if k is None else (k - zero, k - whole)


def _trim(a: Asset, lo: float, hi: float, out: Path) -> float | None:
    """Copy lo..hi of a file without re-encoding the picture. Returns the source time its first frame had, or None if it cannot."""
    start = seek = lo
    if a.kind == "video":
        k = _keyframe_before(a.path, lo)
        if k is None:
            return None
        start, seek = k
        seek += 1e-6 if seek > 0 else 0.0  # printed times are rounded: stay on the keyframe's side of it
    if start <= 0.05 and hi >= a.duration - 0.05:
        return None
    codec = ["-c:v", "copy", "-c:a", "pcm_s16le"] if a.kind == "video" else ["-vn", "-c:a", "pcm_s24le"]
    head = ["-ss", f"{seek:.6f}"] if seek > 0 else []
    r = subprocess.run(
        [ffmpeg(), "-y", "-v", "error", "-nostdin", *head, "-i", a.path, "-t", f"{hi - start:.6f}", "-map", "0:v:0?", "-map", "0:a?", *codec, "-map_metadata", "-1", "-write_tmcd", "0", str(out)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if r.returncode or not out.exists() or (a.kind == "video" and not _same_pictures(a.path, str(out), start, hi - start)):
        out.unlink(missing_ok=True)
        return None
    return start


def _same_pictures(old: str, new: str, start: float, length: float) -> bool:
    """Whether the copy shows the same frames at the same times: some files do not survive a cut without re-encoding."""
    from ..media.decode import VideoReader

    a, b = VideoReader(old, hw=False), VideoReader(new, hw=False)
    try:
        for t in (0.0, length * 0.37, length * 0.9):
            x, y = (r.frame(at).to_ndarray(format="gray").astype("int16") for r, at in ((a, start + t), (b, t)))
            if x.shape != y.shape or abs(x - y).mean() > 0.5:
                return False
        return True
    except UserError:
        return False
    finally:
        a.close()
        b.close()


def _spans(doc: Project, handle: float) -> dict[str, tuple[float, float]]:
    """Used source range per asset, for assets that can be cut safely."""
    out: dict[str, tuple[float, float]] = {}
    fixed: set[str] = set()  # used in ways that depend on the file's own clock
    every: list[Clip] = [c for s in doc.sequences.values() for t in s.tracks for c in t.clips]
    for c in every:
        rest = c.model_dump(mode="json", exclude={"asset", "id", "name", "note"}, exclude_defaults=True)
        others = {s for s in _strings(rest) if s in doc.assets}
        if others and c.asset:
            others.add(c.asset)
        if c.asset and (c.retime.loop or (c.follow or any(m.track for m in c.masks))):
            others.add(c.asset)
        fixed |= others
        if c.kind in ("video", "audio") and c.asset:
            a, b = tl.source_range(c)
            v = max(1.0, c.retime.speed)
            pad = handle + max(c.audio.lead, c.audio.tail, *(t.duration for t in (c.transition_in, c.transition_out) if t), 0.0) * v
            lo, hi = out.get(c.asset, (1e12, 0.0))
            out[c.asset] = (min(lo, a - pad), max(hi, b + pad))
    fixed |= {a.derived_from for a in doc.assets.values() if a.derived_from} | {t.get("asset") or "" for t in doc.tracks_data.values()}
    fixed |= {s for q in doc.sequences.values() for s in _strings(q.model_dump(mode="json", include={"effects", "master_fx", "buses", "camera"})) if s in doc.assets}
    return {k: (max(0.0, lo), min(doc.assets[k].duration, hi)) for k, (lo, hi) in out.items() if k not in fixed and doc.assets[k].kind in ("video", "audio")}


def _settle(doc: Project, needed: set[str], bare: bool) -> dict[str, Shown]:
    """Every file takes its covers along, also those it has through a file that stays behind. Returns, by path, the files that get a covered copy."""
    if d := next(iter(doubts(doc, needed)), None):
        raise UserError(refusal(d[0], d[1]), way_out(*d))
    pictures = {k: shown(doc, a) for k, a in doc.assets.items() if a.kind in PICTURES and k in needed}
    looked = {k: next((q.private for q in alike(doc, doc.assets[k]) if q.private), {}) for k, a in pictures.items() if a.covers}
    for k, private in looked.items():
        a = doc.assets[k]
        a.covers = [c.model_copy(deep=True) for c in pictures[k].covers]
        a.private = private if bare else {q: private[q] for q in ("range", "ranges", "what", "faces") if q in private}  # not the words that were looked for
    return {} if bare else {str(Path(pictures[k].path).resolve()): pictures[k] for k in looked}


def _beside(doc: Project, f: Path) -> Path:
    """A file that a page shows: the covered copy of it when the project covers something in it, still of the kind that its name says."""
    if not any(Path(a.path).name == f.name for a in doc.assets.values()):
        return f
    a = on_disk(doc, f)
    if not a.covers:
        return f
    made = Path(file(a))
    if f.suffix.lower() != ".svg":
        return made
    page = made.with_suffix(".svg")
    page.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{a.width}" height="{a.height}" viewBox="0 0 {a.width} {a.height}"><image width="{a.width}" height="{a.height}" href="data:image/png;base64,{base64.b64encode(made.read_bytes()).decode()}"/></svg>')
    return page


def pack(st: ProjectStore, path: Path, o: dict[str, Any], progress: Callable[[float, str], None], cancelled: Callable[[], bool]) -> dict[str, Any]:
    doc = st.doc.model_copy(deep=True)
    text = [s for q in doc.sequences.values() for s in _strings(q.model_dump(mode="json"))] + _strings(doc.brand)
    used = {s for s in text if s in doc.assets} | {a.id for a in doc.assets.values() if a.kind in ("font", "lut") or a.name in text}
    used |= {str(t.get("asset")) for t in doc.tracks_data.values() if t.get("asset") in doc.assets}
    left = [a.name for a in doc.assets.values() if a.id not in used]
    names = [a.name for a in doc.assets.values() if (a.id in used or o.get("all_media")) and covers_for(doc, a)]
    covered = _settle(doc, set(doc.assets) if o.get("all_media") else used & set(doc.assets), bool(o.get("originals")))
    if not o.get("all_media"):
        doc.assets = {k: a for k, a in doc.assets.items() if k in used}
    missing = [a.name for a in doc.assets.values() if not Path(a.path).exists()]
    spans = _spans(doc, float(o.get("handles", 1.0))) if o.get("trim") else {}
    tmp = cache_dir("bundle") / f"{doc.id}-{id(doc):x}"
    tmp.mkdir(parents=True, exist_ok=True)
    trimmed: dict[str, float] = {}
    table: dict[str, str] = {}
    files: list[tuple[Path, str]] = []
    try:
        for i, a in enumerate(doc.assets.values()):
            if cancelled():
                raise UserError("Cancelled")
            progress(0.4 * i / max(1, len(doc.assets)), f"collecting {a.name}")
            src, first = Path(a.path), a.path
            if not src.exists():
                continue
            name = re.sub(r"[^\w.\- ]", "_", src.name)
            if q := covered.get(str(src.resolve())):
                progress(0.4 * i / max(1, len(doc.assets)), f"drawing the covers into {a.name}")
                src = Path(file(q))
                name, a.path, a.mtime = Path(name).stem + src.suffix, str(src), src.stat().st_mtime
                if a.kind == "svg":
                    a.kind = "image"
            if a.id in spans:
                cut = tmp / f"{a.id}{'.mov' if a.kind == 'video' else '.wav'}"
                at = _trim(a, *spans[a.id], cut)
                if at is not None and cut.stat().st_size < src.stat().st_size * SAVING:
                    trimmed[a.id] = at
                    for c in a.covers:  # their times are those of the file
                        c.paths = [[[q[0] if q[0] < 0 or q[0] > 5e4 else round(q[0] - at, 4), *q[1:]] for q in path] for path in c.paths]
                    src, name = cut, Path(name).stem + cut.suffix
                    from ..media.probe import probe

                    b = probe(cut)
                    a.duration, a.size_bytes, a.has_audio = b.duration, b.size_bytes, b.has_audio
                    a.info = {**b.info, "trimmed_from": {"start": round(at, 6)}}
                    a.derived_from = None  # its times are no longer those of the file it was made from
                    a.private = {k: v for k, v in a.private.items() if k not in ("range", "ranges")}
            arc = f"media/{a.id}/{name}"
            files.append((src, arc))
            table[first] = arc
            a.path = arc
        # Files used by path rather than as assets: web pages, LUTs, scripts
        raw = json.loads(doc.model_dump_json(exclude_defaults=True))
        for n, s in enumerate(sorted({x for x in _strings(raw["sequences"]) if x.startswith("/") and x not in table and Path(x).is_file()})):
            f = Path(s)
            group = [f] if f.suffix.lower() not in (".html", ".htm") else [q for q in sorted(f.parent.rglob("*")) if q.is_file()]
            if len(group) > 500 or sum(q.stat().st_size for q in group) > 200e6:
                group = [f]
            files += [(q if o.get("originals") else _beside(st.doc, q), f"media/files{n}/{q.relative_to(f.parent).as_posix()}") for q in group]
            table[s] = f"media/files{n}/{f.name}"
        raw = _swap(raw, table)
        raw["sequences"] = {k: _shift(s, trimmed) for k, s in raw["sequences"].items()}
        extra: list[tuple[str, str]] = []
        for f in sorted((st.folder / "transcripts").glob("*.json")):
            aid = f.name.split(".")[0]
            if aid in doc.assets:
                t = json.loads(f.read_text())
                if aid in trimmed:
                    t = _shift_words(t, trimmed[aid], doc.assets[aid].duration)
                extra.append((f"transcripts/{f.name}", json.dumps(t, ensure_ascii=False)))
        dropped = []
        for f in sorted((st.folder / "analysis").rglob("*.json")):
            aid = f.relative_to(st.folder / "analysis").parts[0]
            if aid in trimmed:
                dropped.append(aid)
            elif aid in doc.assets:
                text_ = f.read_text()
                if doc.assets[aid].covers and not o.get("originals"):  # what is covered in the picture is not packed as words
                    if f.stem in READ or f.stem == "recording":
                        continue
                    text_ = json.dumps(quiet(json.loads(text_), settings(st.doc, st.doc.assets[aid])), ensure_ascii=False)
                extra.append((f"analysis/{f.relative_to(st.folder / 'analysis').as_posix()}", text_))
        total = sum(f.stat().st_size for f, _ in files) or 1
        part = path.with_name(path.name + ".part")
        done = 0
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.writestr("bundle.json", json.dumps({"framewright_bundle": FORMAT, "version": __version__, "project": doc.id}), zipfile.ZIP_DEFLATED)
            z.writestr("project.json", json.dumps(raw, indent=1, ensure_ascii=False), zipfile.ZIP_DEFLATED)
            for name, data in extra:
                z.writestr(name, data, zipfile.ZIP_DEFLATED)
            for f, arc in files:
                if cancelled():
                    raise UserError("Cancelled")
                z.write(f, arc)
                done += f.stat().st_size
                progress(0.4 + 0.6 * done / total, f"packing {f.name}")
        part.replace(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
    return {
        "path": str(path), "mb": round(path.stat().st_size / 1e6, 1), "media_files": len(files),
        **({"private": f"The bundle holds the original files of {', '.join(names)}: private places are covered in the project only. Don't pass it on" if o.get("originals") else f"{', '.join(names)}: packed with the covers drawn in, without the original files. What is said in the sound and in the transcript is not covered. options.originals=true packs the originals, for yourself only"} if names else {}),
        **({"trimmed": {doc.assets[k].name: f"starts at {v:.2f}s of the original" for k, v in trimmed.items()}} if o.get("trim") else {}),
        **({"missing_media": missing} if missing else {}),
        **({"unused_media_left_out": left} if left and not o.get("all_media") else {}),
        **({"analysis_left_out": sorted(set(dropped)), "why": "analysis of trimmed files no longer matches their times; run it again if needed"} if dropped else {}),
    }  # fmt: skip


def _shift(seq: dict[str, Any], trimmed: dict[str, float]) -> dict[str, Any]:
    """Source times of clips whose file now starts later."""
    for t in seq.get("tracks", []):
        for c in t.get("clips", []):
            d = trimmed.get(c.get("asset", ""))
            if d and c["kind"] in ("video", "audio"):
                c["src_in"] = round(max(0.0, c.get("src_in", 0.0) - d), 6)
                if c.get("retime", {}).get("freeze") is not None:
                    c["retime"]["freeze"] = round(max(0.0, c["retime"]["freeze"] - d), 6)
    return seq


def _shift_words(t: dict[str, Any], start: float, dur: float) -> dict[str, Any]:
    def move(rows: list[Any]) -> list[Any]:
        return [{**w, "t0": round(max(0.0, w["t0"] - start), 4), "t1": round(min(dur, w["t1"] - start), 4)} for w in rows if w["t1"] > start and w["t0"] < start + dur]

    return {k: move(v) if isinstance(v, list) and v and isinstance(v[0], dict) and "t0" in v[0] and "t1" in v[0] else v for k, v in t.items()}


def unpack(eng: Any, path: Path, name: str | None = None) -> dict[str, Any]:
    """Open a bundle as a new project."""
    lib = eng.library
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise UserError(f"{path.name} is not a zip file") from None
    with z:
        names = z.namelist()
        if "project.json" not in names:
            raise UserError(f"{path.name} is not a Framewright project bundle", "Bundles are made with interchange(action='export', path='name.zip')")
        safe = [n for n in names if not n.endswith("/") and not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts and "\\" not in n and n.split("/")[0] in ("media", "transcripts", "analysis")]
        try:
            doc = Project.model_validate_json(z.read("project.json"))
        except ValidationError as e:
            raise UserError(f"{path.name} holds no valid project: {explain(e)}") from None
        size = sum(i.file_size for i in z.infolist())
        if size > shutil.disk_usage(lib.root).free * 0.95:
            raise UserError(f"Not enough disk space: the bundle needs {size / 1e9:.1f} GB")
        title = name or doc.name
        pid, n = slugify(title), 2
        while (lib.root / pid).exists():
            pid, n = f"{slugify(title)}-{n}", n + 1
        folder = lib.root / pid
        folder.mkdir(parents=True)
        try:
            for m in safe:
                dest = folder / m
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            raw = json.loads(doc.model_dump_json(exclude_defaults=True))
            raw = _swap(raw, {s: str(folder / s) for s in _strings(raw) if s.startswith("media/") and (folder / s).is_file()})
            raw["id"], raw["name"] = pid, title
            missing = []
            for a in raw.get("assets", {}).values():
                p = Path(a["path"])
                if p.is_file():
                    a["mtime"] = p.stat().st_mtime
                else:
                    missing.append(a.get("name") or a["path"])
            (folder / "project.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False))
            st = lib.get(pid)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            lib.open.pop(pid, None)
            raise
    for a in st.doc.assets.values():
        if a.kind == "font" and Path(a.path).exists():
            from ..render.fonts import registry, user_fonts

            dest = user_fonts() / Path(a.path).name
            if not dest.exists():
                shutil.copy(a.path, dest)
            registry().add_file(dest)
    return {"project": pid, "name": title, "folder": str(folder), "sequences": [s.id for s in st.doc.sequences.values()], "media_files": sum(1 for n in safe if n.startswith("media/")), **({"missing_media": missing} if missing else {})}
