"""The agent-facing tools. One function each; signature and docstring are the MCP contract."""

from __future__ import annotations

import glob
import inspect
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, ValidationError, create_model

from ..core import timeline as tl
from ..core import transcript as tx
from ..core.errors import UserError
from ..core.model import Project, explain
from ..core.store import ProjectStore
from ..core.spoken import seq_time
from ..core.timecode import fmt, parse_time
from ..core.written import keep_sources
from . import describe as ds
from . import privacy
from . import visual as vis
from .engine import Engine, JobState, jpeg, png


@dataclass
class Out:
    """Tool result: data for the model plus pictures."""

    data: Any = None
    images: list[tuple[bytes, str]] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    doc: str
    model: Any
    read_only: bool

    def schema(self) -> dict[str, Any]:
        s = self.model.model_json_schema()
        s.pop("title", None)
        for p in s.get("properties", {}).values():
            p.pop("title", None)
        return s


TOOLS: dict[str, Tool] = {}


def tool(read_only: bool = False) -> Callable[[Any], Any]:
    def deco(fn: Any) -> Any:
        sig = inspect.signature(fn, eval_str=True)
        fields = {n: (p.annotation, ... if p.default is inspect.Parameter.empty else p.default) for n, p in list(sig.parameters.items())[1:]}
        TOOLS[fn.__name__] = Tool(fn.__name__, fn, inspect.cleandoc(fn.__doc__ or ""), create_model(fn.__name__, __config__=ConfigDict(extra="forbid"), **fields), read_only)  # type: ignore[call-overload]
        return fn

    return deco


def call(eng: Engine, name: str, args: dict[str, Any]) -> Out:
    t = TOOLS.get(name)
    if t is None:
        raise UserError(f"Unknown tool {name!r}", f"Tools: {', '.join(TOOLS)}")
    try:
        m = t.model.model_validate(args)
    except ValidationError as e:
        raise UserError(f"{name}: {explain(e)}", f"Parameters: {', '.join(t.model.model_fields)}") from None
    try:
        r = t.fn(eng, **{n: getattr(m, n) for n in t.model.model_fields})
    except (TypeError, ValueError, KeyError, AttributeError, ArithmeticError):
        _blame(eng, args)
        raise
    except UserError as e:
        if "Expected" in e.message or "Not a colour" in e.message:
            _blame(eng, args)
        raise
    return r if isinstance(r, Out) else Out(r)


def _blame(eng: Engine, args: dict[str, Any], only: set[str] | None = None) -> None:
    """A project may hold a value from before values were checked, or from a file edited by hand. Then the message names the clip, not our code."""
    from ..ops import values

    try:
        doc = eng.store(str(args.get("project"))).doc
    except UserError:
        return
    for where, c, q in (x for s in doc.sequences if only is None or s in only for x in values.everything(doc, s)):
        if not q.range:
            fix = f'edit: {{"op": "set", "clip": "{c.id}", "{values.short_name(q.path)}": ...}}. ' if c else ""
            raise UserError(f"{where} holds a value that cannot be used. {q.what}", fix + q.hint) from None


def _size(f: str, kind: str = "photo") -> tuple[int, int]:
    from ..core import places

    even = lambda w, h: (w, h) if kind == "photo" else (w // 2 * 2, h // 2 * 2)  # noqa: E731 - video codecs store colour for pairs of pixels
    if q := places.named_size(f):
        return even(*q)
    m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)", f.strip())
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        if 16 <= w <= 8192 and 16 <= h <= 8192:
            return even(w, h)
        raise UserError(f"{f} is out of range", "16 to 8192 px a side")
    import difflib

    near = difflib.get_close_matches(f.strip().lower().replace(" ", "_"), [*places.SHAPES, *places.PLACES, *places.ALSO], 4, 0.45)
    raise UserError(f"Unknown format {f!r}", f"Use WIDTHxHEIGHT up to 8192, {', '.join(places.SHAPES)}, or a place from catalog(kind=\"places\")" + (f"; close: {', '.join(near)}" if near else ""))


# --------------------------------------------------------------------------- projects


@tool()
def project_create(eng: Engine, name: str, format: str = "16:9", fps: float | None = None, kind: Literal["video", "photo"] = "video", background: str = "#000000") -> Any:
    """Start a project (nothing planned yet: help("make")). format: 16:9, 9:16, 1:1, 4:5, 3:4, 4k, ..., WIDTHxHEIGHT, or a place by name: youtube_thumbnail, app_store_iphone,
    app_preview_iphone, play_feature, steam_header, og_image, instagram_grid (catalog(kind="places") lists them with their rules). kind "photo"
    is a single-frame canvas edited with the same operations. Returns the project id every other tool needs. A video project starts
    with tracks v1 (Main), v2 (Overlay), a1 (Music). fps omitted = 30, or 24 or 25 when the first footage on the timeline needs that to
    play evenly."""
    w, h = _size(format, kind)
    st = eng.library.create(name, w, h, fps, kind, background)
    eng.emit(type="projects")
    out = {"project": st.doc.id, "sequence": "main", "size": f"{w}x{h}", "fps": st.doc.seq(None).fps, "folder": str(st.folder)}
    if (w, h) != _size(format):
        out["note"] = "Video needs even sides, so the size was rounded down; kind=\"photo\" keeps odd sizes exactly"
    return out


@tool(read_only=True)
def project_list(eng: Engine) -> Any:
    """All projects, latest first."""
    return {"projects": eng.library.list()}


@tool(read_only=True)
def project_get(eng: Engine, project: str, sequence: str | None = None, detail: Literal["timeline", "assets", "all", "json"] = "all", clip: str | None = None, range: list[float] | None = None, map: bool = False) -> Any:
    """Read a project: its media and a compact line per clip. clip=<id or name> returns every setting of one clip. range=[from, to] limits the
    timeline to those seconds. map=true adds a picture of the timeline. detail="json" gives the raw document of the sequence."""
    st = eng.store(project)
    doc = st.doc
    seq = doc.seq(sequence)
    if clip:
        from ..ops.registry import Ed

        hit = next((s.find(clip) for s in [seq, *doc.sequences.values()] if s.find(clip)), None) or Ed(doc, seq).find(clip)
        return {"track": hit[0].id, **ds.full_clip(hit[1], detail == "json")}
    if range:
        seq = seq.model_copy(deep=True)
        for t in seq.tracks:
            t.clips = [c for c in t.clips if c.end > range[0] and c.start < range[1]]
    if detail == "json":
        return seq.model_dump(mode="json", exclude_defaults=True)
    out: dict[str, Any] = {"project": doc.id, "name": doc.name, "kind": doc.kind}
    if detail in ("assets", "all"):
        out["assets"] = [ds.asset_line(doc, a) for a in doc.assets.values()] or "none yet: media_import"
    if detail in ("timeline", "all"):
        out["timeline"] = ds.sequence_text(doc, seq)
        others = [f"{s.id} \"{s.name}\" {s.width}x{s.height} {s.end():.1f}s" for s in doc.sequences.values() if s.id != seq.id]
        if others:
            out["other_sequences"] = others
    if doc.tracks_data:
        out["motion_tracks"] = [f"{k} {v.get('name', '')} of {v.get('asset')}" for k, v in doc.tracks_data.items()]
    if doc.brand:
        out["brand"] = doc.brand
    if doc.notes:
        out["notes"] = doc.notes
    from .pointing import waiting

    if n := waiting(st):
        out["from_the_person"] = f"{n} open {'note' if n == 1 else 'notes'} left in the viewer: viewer(project) shows them"
    r = Out(out)
    if map:
        r.images.append((png(vis.timeline_map(seq, names={a.id: a.name for a in doc.assets.values()})), "image/png"))
    return r


@tool()
def project_history(eng: Engine, project: str, action: Literal["list", "undo", "redo", "snapshot", "restore", "duplicate", "delete", "rename", "notes", "brand"], steps: int = 1, name: str | None = None, value: Any = None) -> Any:
    """Undo/redo (every edit is one step), named snapshots to return to, copies, brand kit and notes.
    snapshot/restore/duplicate/rename take name. notes: value=text kept with the project. brand: value={"colors": [...], "fonts": {...},
    "logo": asset id, "cursor": {"image": asset id, "size": 2.4, "color": "#..."} (for screen_polish), "caption_styles": {name: {"based_on": "hormozi", ...}}, "voices": {"ro": "<ElevenLabs voice, name or id>"}, "pronounce":
    {"plyro": "pliro", "ro": {"API": "a-pe-i"}}} (how voices say names; captions keep the written form). delete moves the project to the trash folder."""
    st = eng.store(project)
    if action == "list":
        return {"undoable": [f"{h['at']} {h['label']}" for h in reversed(st.history(steps if steps > 1 else 20))], "snapshots": st.snapshots()}
    if action in ("undo", "redo"):
        before, was = st.doc.model_dump(mode="json"), st.doc
        done = st.undo(steps) if action == "undo" else st.redo(steps)
        if not done:
            raise UserError(f"Nothing to {action}")
        eng.emit(type="project", project=st.doc.id, rev=st.rev)
        return {action: done, "changes": ds.diff(before, st.doc) or "nothing on the timeline", "duration": round(st.doc.seq().end(), 2), **privacy.opened(was, st.doc)}
    if action == "delete":
        p = eng.library.delete(st.doc.id)
        eng.emit(type="projects")
        return {"moved_to": str(p)}
    if action in ("notes", "brand"):
        with st.edit(f"set {action}") as doc:
            if action == "notes":
                doc.notes = str(value or "")
            else:
                new = dict(value or {})
                if "pronounce" in new:  # entries add up; null removes one
                    from ..ai._speech_spoken import book, join_books

                    new["pronounce"] = join_books(doc.brand.get("pronounce"), new["pronounce"])
                    book(new["pronounce"], "en")
                if "voices" in new:  # one per language; null removes one
                    given = new["voices"] or {}
                    if not isinstance(given, dict) or not all(re.fullmatch(r"[a-z]{2,3}([-_]\w+)?", str(k), re.IGNORECASE) and (v is None or isinstance(v, str)) for k, v in given.items()):
                        raise UserError("voices must name one voice per language", 'Example: {"voices": {"ro": "Ioana", "en": "<voice id>"}}')
                    new["voices"] = {k: v for k, v in {**(doc.brand.get("voices") or {}), **given}.items() if v}
                doc.brand = {**doc.brand, **new}
        return {action: getattr(st.doc, action)}
    if not name:
        raise UserError(f"{action} needs a name")
    if action == "snapshot":
        st.snapshot(name)
        return {"snapshots": st.snapshots()}
    if action == "restore":
        before, was = st.doc.model_dump(mode="json"), st.doc
        st.restore(name)
        kept = privacy.keep(st, was)
        eng.emit(type="project", project=st.doc.id, rev=st.rev)
        return {"restored": name, "changes": ds.diff(before, st.doc) or "nothing on the timeline", "duration": round(st.doc.seq().end(), 2), **kept}
    if action == "rename":
        with st.edit("rename") as doc:
            doc.name = name
        return {"name": name}
    n = eng.library.duplicate(st.doc.id, name)
    import subprocess

    old, new = str(st.folder.resolve()) + "/", str(n.folder.resolve()) + "/"
    inside = {Path(a.path).resolve().relative_to(st.folder.resolve()).parts[0] for a in st.doc.assets.values() if str(Path(a.path).resolve()).startswith(old)}
    for sub in sorted({"transcripts", "analysis", "snapshots", "recordings", *inside}):
        if (st.folder / sub).is_dir():  # cp -c shares the blocks on disk, so copies of films cost nothing
            subprocess.run(["/bin/cp", "-cRp", str(st.folder / sub) + "/", str(n.folder / sub)], check=True)
    if inside:
        with n.edit("own copies of its files") as doc:
            for a in doc.assets.values():
                if (q := str(Path(a.path).resolve())).startswith(old):
                    a.path = new + q[len(old) :]
                    a.mtime = Path(a.path).stat().st_mtime
        for f in (n.folder / "snapshots").glob("*.json"):
            d = json.loads(f.read_text())
            for x in d.get("assets", {}).values():
                if (q := str(Path(x["path"]).resolve())).startswith(old):
                    x["path"] = new + q[len(old) :]
            f.write_text(json.dumps(d))
    return {"project": n.doc.id, "snapshots": n.snapshots(), "undo_history": "starts fresh in the copy"}


# --------------------------------------------------------------------------- media


def _attach(st: ProjectStore, paths: list[Path], tags: list[str], url: str | None = None) -> list[Any]:
    from ..media.probe import probe

    out = []
    new = []
    for p in paths:
        a = probe(p)
        if a.kind == "video" and a.has_alpha and a.info.get("codec") in ("vp8", "vp9"):
            a = _vpx_alpha(a)
        a.tags, a.source_url = tags, url
        new.append(a)
    with st.edit(f"import {len(new)} file(s)") as doc:
        for a in new:
            same = next((q for q in doc.assets.values() if q.path == a.path and q.mtime == a.mtime), None)
            if same:
                out.append(same)
                continue
            doc.assets[a.id] = a
            out.append(a)
    return out


def _vpx_alpha(a: Any) -> Any:
    """FFmpeg's own VP8/VP9 decoders drop alpha; keep it by converting once."""
    import hashlib
    import subprocess

    from ..core.paths import cache_dir, ffmpeg
    from ..media.probe import probe

    f = cache_dir("imports") / (hashlib.sha1(f"{a.path}{a.mtime}".encode()).hexdigest()[:20] + ".mov")
    if not f.exists():
        dec = "libvpx-vp9" if a.info["codec"] == "vp9" else "libvpx"
        r = subprocess.run([ffmpeg(), "-y", "-v", "error", "-c:v", dec, "-i", a.path, "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le", "-c:a", "pcm_s16le", str(f)], capture_output=True, text=True)
        if r.returncode:
            raise UserError(f"Could not convert {a.name}: {r.stderr[-300:]}")
    b = probe(f)
    b.name = a.name
    return b


@tool()
def media_import(eng: Engine, project: str, paths: list[str], tags: list[str] = [], recursive: bool = False) -> Any:  # noqa: B006
    """Bring files into the project (they stay where they are). paths: files, folders, globs, or web URLs (direct files, and pages yt-dlp
    supports; only use material you have the right to use). Video, audio, images (HEIC, RAW, PSD, SVG...), .cube LUTs, fonts, subtitles."""
    from ..media.probe import DATA_EXT, FONT_EXT, IMAGE_EXT, RAW_EXT

    st = eng.store(project)
    ok = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".mxf", ".mpg", ".wmv", ".flv", ".3gp", ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".gif", ".svg", ".psd", ".psb", ".cube", ".3dl"} | IMAGE_EXT | RAW_EXT | FONT_EXT | DATA_EXT
    files: list[Path] = []
    got: list[Any] = []
    skipped: list[str] = []
    for s in paths:
        if re.match(r"https?://", s):
            files_u = _download(eng, st, s)
            got += _attach(st, files_u, tags, s)
            continue
        p = Path(s).expanduser()
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            files += sorted(f for f in it if f.is_file() and f.suffix.lower() in ok and not f.name.startswith("."))
        elif any(ch in s for ch in "*?[") and not p.exists():
            m = sorted(Path(x) for x in glob.glob(str(p), recursive=True))
            if not m:
                raise UserError(f"Nothing matches {s}")
            files += [f for f in m if f.is_file()]
        else:
            files.append(p)
    if files:
        good = []
        for f in files:
            try:
                got += _attach(st, [f], tags)
                good.append(f)
            except UserError as e:
                if len(files) == 1:
                    raise
                skipped.append(f"{f.name}: {e.message}")
    for a in got:
        if a.kind == "font":
            import shutil

            from ..render.fonts import registry, user_fonts

            dest = user_fonts() / Path(a.path).name
            if not dest.exists():
                shutil.copy(a.path, dest)
            registry().add_file(dest)
    if not got:
        raise UserError("Nothing was imported", "; ".join(skipped[:5]) or None)
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return {"assets": [ds.asset_line(st.doc, st.doc.assets[a.id]) for a in got], **({"skipped": skipped} if skipped else {})}


def _download(eng: Engine, st: ProjectStore, url: str) -> list[Path]:
    import httpx

    dest = st.folder / "media"
    dest.mkdir(exist_ok=True)
    ext = Path(url.split("?")[0]).suffix.lower()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60, headers={"User-Agent": "framewright/0.1"}) as r:
            ct = r.headers.get("content-type", "")
            if r.status_code < 400 and (ct.split("/")[0] in ("video", "audio", "image") or (ext and "html" not in ct)):
                if not ext or len(ext) > 6:
                    sub = ct.split("/")[-1].split(";")[0]
                    ext = "." + ({"jpeg": "jpg", "svg+xml": "svg", "quicktime": "mov", "mpeg": "mp3" if ct.startswith("audio") else "mpg"}.get(sub) or sub)
                stem = re.sub(r"[^\w\-]+", "_", Path(url.split("?")[0]).stem)[:60] or "download"
                f = dest / f"{stem}{ext}"
                n = 2
                while f.exists():
                    f, n = dest / f"{stem}-{n}{ext}", n + 1
                with f.open("wb") as h:
                    for c in r.iter_bytes(1 << 20):
                        h.write(c)
                return [f]
    except httpx.HTTPError as e:
        raise UserError(f"Could not download {url}: {e}") from None
    try:
        import yt_dlp
    except ImportError:
        raise UserError(f"{url} is a web page, not a media file", "Run ./setup.sh extras to add yt-dlp for video pages") from None
    from ..core.paths import ffmpeg

    opts: Any = {"outtmpl": str(dest / "%(title).60s-%(id)s.%(ext)s"), "format": "bv*[height<=2160]+ba/b", "merge_output_format": "mp4", "quiet": True, "noprogress": True, "ffmpeg_location": ffmpeg(), "restrictfilenames": True}
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info: Any = y.extract_info(url)
            items = info.get("entries") or [info]
            return [Path(i["requested_downloads"][0]["filepath"]) for i in items if i.get("requested_downloads")]
    except Exception as e:
        raise UserError(f"Could not fetch {url}: {str(e)[:300]}") from None


@tool()
def record(eng: Engine, project: str, what: Literal["web", "ios", "android", "stills", "again", "screen", "camera", "microphone", "teleprompter", "guide", "product_page"], steps: list[dict[str, Any]] | str | None = None, asset: str | None = None, url: str | None = None, seconds: float | None = None, script: str | None = None, name: str | None = None, options: dict[str, Any] = {}, wait: float = 240) -> Any:  # noqa: B006
    """Film a real app or page yourself, with a log of when and where every tap happened. The result is an asset of the project.
    web: a page in a Chrome of its own (no logins or cookies of the person), driven by steps like a person: [{"do":"open","url":"..."},
    {"do":"type","into":"Password","secret":"DEMO_PASSWORD","film":false}, {"do":"tap","on":"Publish","label":"publish"}, {"do":"scroll",
    "to":"Pricing"}, {"do":"wait","for":"Saved"}]. film=false: done but not filmed. secret: name of an environment variable, never the value.
    options: size (phone, desktop, tablet, 390x844@3), pace, seed, dark, locale, hide, setup (stored values, date, network answers), exact (games).
    stills: app store and web screenshots in full pixels, every step {"do":"shot","label":"home"} in all options sizes, locales, themes.
    ios: a simulator; steps=<Maestro flow .yaml>, or seconds. options: device, secrets. android: the same through adb, not yet tried on a device.
    again: make recording asset= once more after the app changed; op new_take puts it in place of the old one.
    screen (options.camera=true: webcam too), camera, microphone: this Mac, for seconds; with script a teleprompter rolls along. guide: step-by-step page with pictures from
    recording asset=. product_page: screenshots, pictures, texts, price and colours of url. help(topic="record") has everything."""
    from ..capture import run

    st = eng.store(project)
    r = eng.wait(run.start(eng, st, what, steps, asset, url, seconds, script, name, options), wait)
    return Out(r, run.pictures(eng, st, r))


@tool(read_only=True)
def media_view(eng: Engine, project: str, assets: list[str], times: list[Any] | None = None, count: int | None = None, range: list[float] | None = None, scopes: bool = False) -> Any:
    """Look at source media. One video: frames at times, or count frames spread over it (or over range=[from, to]). Several assets: one
    labelled thumbnail each. Audio shows its waveform. scopes=true adds waveform/vectorscope/histogram with numbers for grading."""
    st = eng.store(project)
    from ..media.shown import picture, shown

    def grab(a: Any, ts: list[float], w: int) -> list[np.ndarray]:
        a = shown(st.doc, a)
        if a.kind in ("image", "svg"):
            return [(picture(a, w) * 255).astype(np.uint8)]
        # through the compositor, so colour, rotation and alpha match the export
        d = Project(id="_view", name="v", active="s", assets={a.id: a}, sequences={"s": {"id": "s", "width": a.width // 2 * 2, "height": a.height // 2 * 2, "fps": a.fps or 30, "background": "#00000000", "tracks": [{"id": "v1", "clips": [{"id": f"view{a.id}", "kind": "video", "asset": a.id, "duration": a.duration + 1}]}]}})  # type: ignore[dict-item]
        return eng.frames(d, "s", ts, w, transparent=a.has_alpha)

    al = [st.doc.asset(x) for x in assets]
    r = Out()
    if len(al) == 1:
        a = al[0]
        if a.kind == "audio":
            return _wave(st.doc, a, *(range or ()))
        if a.kind in ("image", "svg"):
            im = grab(a, [], 1400)[0]
            r.data = ds.asset_line(st.doc, a)
            r.images.append((jpeg(vis.over_checker(np.ascontiguousarray(im)), 88), "image/jpeg"))
            if scopes:
                pic, stats = vis.scopes(np.ascontiguousarray(im))
                r.data = {"asset": r.data, "levels": stats}
                r.images.append((png(pic), "image/png"))
            return r
        if times:
            ts = [parse_time(t, a.fps or 30, a.duration) for t in times][:36]
        else:
            lo, hi = range or [0.0, a.duration]
            n = max(1, min(36, count or (12 if hi - lo > 3 else 6)))
            ts = [lo + (hi - lo) * (i + 0.5) / n for i in _r(n)]
        w = 1400 if len(ts) == 1 else 720 if len(ts) <= 6 else 480
        fr = grab(a, ts, min(w, a.width))
        r.data = {"asset": ds.asset_line(st.doc, a), "times": [round(t, 2) for t in ts]}
        r.images.append((jpeg(vis.sheet(fr, [fmt(t) for t in ts])), "image/jpeg"))
        if scopes:
            pic, stats = vis.scopes(fr[len(fr) // 2])
            r.data["levels"] = stats
            r.images.append((png(pic), "image/png"))
        return r
    fr, lb = [], []
    closed: list[str] = []
    for a in al[:30]:
        if a.kind in ("video", "matte", "image", "svg"):
            try:
                f = grab(a, [a.duration * 0.3], 420)[0]
            except UserError as e:  # one that is not shown must not hide the others
                f, a = np.full((315, 420, 4), (60, 60, 60, 255), np.uint8), a.model_copy(update={"name": "NOT SHOWN"})
                closed.append(str(e))
            box = np.zeros((320, 420, 4), np.uint8)
            box[..., 3] = 255
            g = vis.fit(np.ascontiguousarray(f), 420, 320)
            y, x = (320 - g.shape[0]) // 2, (420 - g.shape[1]) // 2
            box[y : y + g.shape[0], x : x + g.shape[1]] = vis.over_checker(g)
            fr.append(box)
            lb.append(f"{a.id} {a.name[:26]} {a.duration:.0f}s" if a.duration else f"{a.id} {a.name[:30]}")
    if not fr:
        raise UserError("None of those assets has a picture")
    r.data = [ds.asset_line(st.doc, a) for a in al]
    if closed:
        r.data = {"assets": r.data, "not_shown": closed}
    r.images.append((jpeg(vis.sheet(fr, lb)), "image/jpeg"))
    return r


def _r(n: int) -> Any:
    import builtins

    return builtins.range(n)


def _wave(doc: Project, a: Any, lo: float = 0.0, hi: float | None = None) -> Out:
    from ..audio.engine import measure
    from ..audio.source import SR, as_float, load

    x = as_float(load(a)[int(lo * SR) : int((hi or min(a.duration, 1200)) * SR)])
    t = tx.load(doc, a.id)
    ws = [(w["t0"], w["t1"], w["text"]) for w in t["words"] if lo <= w["t0"] < (hi or 1e9)] if t else []
    return Out({"asset": ds.asset_line(doc, a), "levels": measure(x)}, [(png(vis.waveform(x, {}, SR, lo, ws if len(ws) < 160 else [])), "image/png")])


@tool()
def media_transcribe(eng: Engine, project: str, assets: list[str] | None = None, language: str | None = None, speakers: int | None = None, diarize: bool = False, vocabulary: list[str] = [], model: str = "auto", wait: float = 240) -> Any:  # noqa: B006
    """Speech to text with word timing, on this Mac. assets omitted = everything with sound on the timeline or in the project.
    vocabulary: names and terms to spell right. diarize=true (or speakers=n) labels who is talking. Returns the text; captions, cut_words,
    remove_silence and remove_fillers then work on it. model: auto (picks by language and length), turbo, parakeet (fastest), large (slowest and most accurate: noisy, mumbled or film dialogue)."""
    st = eng.store(project)
    model = {"whisper-large": "large", "large-v3": "large", "whisper-large-v3": "large", "whisper": "large", "whisper-turbo": "turbo", "large-v3-turbo": "turbo", "parakeet-v3": "parakeet"}.get(model.lower(), model)
    ids = [st.doc.asset(a).id for a in assets] if assets else [a.id for a in st.doc.assets.values() if a.has_audio and a.kind in ("video", "audio") and not set(a.tags) & {"sfx", "music", "stem"}]
    if not ids:
        raise UserError("No media with sound to transcribe")

    def go(j: JobState) -> Any:
        out = {}
        for i, aid in enumerate(ids):
            j.message = f"{aid} ({i + 1}/{len(ids)})"
            eng.run_tool(st, "transcribe", aid, {"language": language, "model": model, "vocabulary": vocabulary or None}, j)
            if diarize or speakers:
                eng.run_tool(st, "diarize", aid, {"num_speakers": speakers}, j)
            t = tx.load(st.doc, aid) or {"words": []}
            ln = tx.text_lines(t["words"])
            unsure = [f"{w['t0']:.2f} {w['text']}" for w in t["words"] if w.get("conf", 1) < 0.45]
            out[aid] = {"language": t.get("lang"), "words": len(t["words"]), **({"unsure": unsure[:30], "unsure_hint": "check these by meaning; model='large' with vocabulary=[...] hears hard recordings better, transcript_edit corrects"} if unsure else {}), "text": [f"[{x['t0']:.2f}-{x['t1']:.2f}] {x.get('speaker', '') + ': ' if x.get('speaker') else ''}{x['text']}" for x in ln[:120]], **({"more_lines": len(ln) - 120} if len(ln) > 120 else {})}
        return {"transcripts": out}

    return eng.wait(eng.submit("transcribe", f"transcribe {len(ids)} file(s)", go, st.doc.id), wait)


@tool(read_only=True)
def transcript_get(eng: Engine, project: str, asset: str | None = None, sequence: str | None = None, start: float = 0, end: float | None = None, words: bool = False, language: str | None = None) -> Any:
    """Read speech as text with times: of the timeline as it is cut now (default), or of one source asset. words=true gives every word with
    exact times for precise cutting."""
    st = eng.store(project)
    if asset:
        t = tx.load(st.doc, st.doc.asset(asset).id, language)
        if not t:
            raise UserError(f"{asset} has no transcript", "Run media_transcribe")
        ws = t["words"]
    else:
        ws = [w.model_dump(exclude_none=True, exclude_defaults=True) for w in tx.timeline_words(st.doc, st.doc.seq(sequence), None, language)]
        if not ws:
            raise UserError("No transcribed speech on the timeline", f"media_transcribe: {', '.join(tx.missing(st.doc, st.doc.seq(sequence))) or 'no clips with sound'}")
    ws = [w for w in ws if w["t1"] > start and (end is None or w["t0"] < end)]
    if words:
        return {"words": " ".join(f"{w['t0']:.2f}|{w['text']}" for w in ws[:1500]), "count": len(ws), "format": "start|word"}
    ln = tx.text_lines(ws)
    return {"lines": [f"[{x['t0']:.2f}-{x['t1']:.2f}] {x.get('speaker', '') + ': ' if x.get('speaker') else ''}{x['text']}" for x in ln[:400]], "words": len(ws), **({"more_lines": len(ln) - 400} if len(ln) > 400 else {})}


@tool()
def transcript_edit(eng: Engine, project: str, asset: str, replace: dict[str, str] | None = None, insert: list[list[Any]] | None = None, speakers: dict[str, str] | None = None, translation: dict[str, Any] | None = None, emoji: dict[str, str] | None = None) -> Any:
    """Correct a transcript; captions update everywhere. replace: {"wrong words": "right words"}. insert: [[t0, t1, "missed words"], ...]
    in source seconds. speakers: {"S1": "Ana"} renames.
    emoji: {"money": "💸"} shows an emoji with that word. translation: {"language": "ro", "lines": [[t0, t1, "text"], ...]} stores your own
    translation, used by captions(lang="ro")."""
    from ..ops.words import kept

    st = eng.store(project)
    a = st.doc.asset(asset)
    t = tx.load(st.doc, a.id)
    if not t:
        raise UserError(f"{a.id} has no transcript", "Run media_transcribe")
    t = json.loads(json.dumps(t))
    done: dict[str, Any] = {}
    for old, new in (replace or {}).items():
        n = at = 0
        while True:
            try:
                i, j = tx.find_phrase(t["words"][at:], old)
            except UserError:
                if n == 0:
                    raise
                break
            i, j = i + at, j + at
            grp, parts = t["words"][i:j], new.split()
            tail = re.search(r"[.,!?;:…]+$", grp[-1]["text"])
            if parts and tail and not re.search(r"[.,!?;:…]$", parts[-1]):
                parts[-1] += tail.group(0)
            t0, t1 = grp[0]["t0"], grp[-1]["t1"]
            tot = sum(len(p) + 1 for p in parts) or 1
            fresh, p0 = [], t0
            for p in parts:
                d = (t1 - t0) * (len(p) + 1) / tot
                fresh.append({**grp[0], "t0": round(p0, 3), "t1": round(p0 + d, 3), "text": p})
                p0 += d
            t["words"][i:j] = fresh
            n += 1
            at = i + len(fresh)  # go on behind the new words, which may contain the old ones
        done[old] = n
    for t0, t1, said in insert or []:
        parts = str(said).split()
        lo, hi = float(t0), float(t1)
        if not parts or hi <= lo:
            raise UserError(f"insert needs [start, end, text] with end after start, got {[t0, t1, said]!r}", "Times are seconds in the source file")
        near = min(t["words"], key=lambda w: abs(w["t0"] - lo), default={})
        tot, p0 = sum(len(p) + 1 for p in parts), lo
        for p in parts:
            d = (hi - lo) * (len(p) + 1) / tot
            t["words"].append({"t0": round(p0, 3), "t1": round(p0 + d, 3), "text": p, **({"speaker": near["speaker"]} if near.get("speaker") else {})})
            p0 += d
        t["words"].sort(key=lambda w: w["t0"])
        done[f"inserted at {lo:g}"] = len(parts)
    for w in t["words"]:
        if speakers and w.get("speaker") in speakers:
            w["speaker"] = speakers[w["speaker"]]
        k = w["text"].lower().strip('.,!?;:"')
        if emoji and k in emoji:
            w["emoji"] = emoji[k]
    with kept(st, "correct the transcript") as after:
        tx.save(st.doc, a.id, t)
    if translation:
        from ..core.model import Word
        from ..interchange.subtitles import words_from_cues

        ws = words_from_cues([Word(t0=q[0], t1=q[1], text=q[2]) for q in translation["lines"]])
        tx.save(st.doc, a.id, {"lang": translation["language"], "words": [w.model_dump(exclude_none=True) for w in ws]}, translation["language"])
        done["translation"] = f"{translation['language']}: {len(ws)} words"
    eng.emit(type="project", project=st.doc.id, rev=st.rev)
    return {"changed": done or "ok", **after}


@tool()
def media_tool(eng: Engine, project: str, tool: str, asset: str | None = None, params: dict[str, Any] = {}, used_only: bool = False, wait: float = 240) -> Any:  # noqa: B006
    """Run an analysis or AI tool on an asset, on this Mac (only tts sends its text to ElevenLabs). New files become assets of the project. Examples: scene_detect, silence_detect,
    find_highlights, beat_detect, voice_isolate, separate_stems, enhance_speech, diarize, tts, music_compose, remove_background, segment_object, track,
    detect_faces, reframe_path, stabilize, depth, interpolate_frames, upscale, denoise_video, inpaint, ocr, describe_shots, sync_offset.
    catalog(kind="media_tools") lists all, catalog(kind="media_tools", id=...) gives one with its parameters. Long ones return a job id; results are cached. used_only=true works only on the
    part of the asset that is on the timeline: cut first, then run slow tools (upscale, denoise_video, inpaint) that way. None invents people or
    scenes: help("make") says where such clips come from."""
    st = eng.store(project)
    from ..ai.registry import check_params, get

    t = get(tool)
    aid = st.doc.asset(asset).id if asset else None
    if used_only:
        if not {"start", "end"} <= set(t.params):
            raise UserError(f"{t.id} always works on the whole asset", "Leave used_only out")
        spans = [tl.source_range(c) for q in st.doc.sequences.values() for tr in q.tracks for c in tr.clips if c.asset == aid]
        if not spans:
            raise UserError(f"{aid} is not on any timeline yet", "Add it first, or give params.start and params.end")
        a0 = st.doc.asset(aid or "")
        params = {**params, "start": round(max(0.0, min(x for x, _ in spans) - 0.5), 2), "end": round(min(a0.duration, max(y for _, y in spans) + 0.5), 2)}
    check_params(t, params)
    j = eng.submit("tool", f"{tool} {aid or ''}".strip(), lambda q: eng.run_tool(st, tool, aid, params, q), st.doc.id)
    return _with_pictures(eng.wait(j, wait))


@tool()
def dub(eng: Engine, project: str, to: str, sequence: str | None = None, clip: str | None = None, asset: str | None = None, lines: list[Any] | dict[str, str] | None = None, voices: str | dict[str, str] | None = None, speakers: int | None = None, source: str | None = None, captions: bool | str = True, pronounce: dict[str, Any] | None = None, plan_only: bool = False, replace: bool = False, name: str | None = None, spend: int | None = None, account: str | None = None, wait: float = 240) -> Any:
    """Dub speech into another language in one step: transcript, translation, an ElevenLabs voice for every sentence in the time of the old
    one, music and effects kept, captions in the new language. Only the new lines leave this Mac, and they cost characters of the account. Works on a sequence (default: the active one), one clip of it, or an asset;
    the result is a new sequence and the original stays as it is. to: ro, en, es... Start with plan_only=true, which is free (sentences with
    their seconds, a machine translation, max_characters, the price), then lines=[your text per sentence] or lines={"3": "one better line"}; "" leaves a
    sentence silent. voices: a name or id for everybody or {"S1": id, "S2": id}; left out, speakers get different voices of their own kind.
    spend: the number of characters you were told, needed above 1000. Lines that were paid for before are used again.
    speakers: how many people talk, when known. captions: false, or a caption style. replace=true overwrites the version made before.
    The reply names lines that do not fit their time, with a shorter wording, and words the voice may have said wrong."""
    from ..ai import _speech_models as models
    from .dubbing import dub as run

    st = eng.store(project)
    st.refresh()

    def work(q: JobState) -> Any:
        try:
            return run(eng, st, q, to, sequence, asset, clip, lines, voices, speakers, source, captions, name, replace, plan_only, pronounce, spend, account)
        finally:
            models.unload()  # several models take turns; none of them is needed until the next time

    j = eng.submit("dub", f"dub {asset or clip or sequence or st.doc.name} to {to}", work, st.doc.id)
    return eng.wait(j, wait)


@tool(read_only=True)
def media_search(eng: Engine, project: str, query: str, kind: Literal["all", "speech", "visual", "names"] = "all", limit: int = 12) -> Any:
    """Find moments across all media: words that are spoken, things that are seen (after media_tool index_visual), file names and tags."""
    st = eng.store(project)
    out: dict[str, Any] = {}
    q = query.lower()
    if kind in ("all", "speech"):
        hits = []
        for a in st.doc.assets.values():
            t = tx.load(st.doc, a.id)
            if t:
                hits += [{"asset": a.id, "name": a.name, "at": x["t0"], "text": x["text"]} for x in tx.text_lines(t["words"]) if q in x["text"].lower() or all(w in x["text"].lower() for w in q.split())]
        out["speech"] = hits[:limit]
    if kind in ("all", "names"):
        out["files"] = [ds.asset_line(st.doc, a) for a in st.doc.assets.values() if q in a.name.lower() or any(q in g.lower() for g in a.tags) or q in a.note.lower()][:limit]
    if kind in ("all", "visual"):
        found = []
        for a in st.doc.assets.values():
            if (st.folder / "analysis" / a.id / "index_visual.json").exists():
                r = eng.run_tool(st, "search_visual", a.id, {"query": query}, JobState("x", "x", "x"))
                found += [{"asset": a.id, "name": a.name, **m} for m in r.get("matches", [])]
        found.sort(key=lambda m: -m.get("score", 0))
        out["visual"] = found[:limit] or "no visual index; run media_tool index_visual on the assets first"
    return out


# --------------------------------------------------------------------------- editing


# These work on the project, so running them once for every sequence would do them several times over
WHOLE = ("add_sequence", "remove_sequence", "activate", "save_template", "apply_template", "remove_template", "set_asset", "remove_asset")


def _versions(doc: Project, sequence: str | list[str] | None) -> list[str] | None:
    """The sequences an edit runs on, or None when it is one."""
    if isinstance(sequence, str) and (sequence != "all" or any("all" in (s.id, s.name) for s in doc.sequences.values())) or sequence is None:
        return None
    if isinstance(sequence, list):
        if not sequence:
            raise UserError("The list of sequences is empty", f"Sequences: {', '.join(doc.sequences)}, or \"all\"")
        return list(dict.fromkeys(doc.seq(q).id for q in sequence))
    inner = {c.sequence for s in doc.sequences.values() for t in s.tracks for c in t.clips if c.sequence}
    return [s.id for s in doc.sequences.values() if s.id not in inner and any(t.clips for t in s.tracks)] or [doc.active]


@tool()
def edit(eng: Engine, project: str, ops: list[dict[str, Any]], sequence: str | list[str] | None = None, dry_run: bool = False, show: list[Any] | None = None, label: str | None = None) -> Any:
    """Change the timeline. ops run in order as ONE undoable step; if any fails nothing changes and the message says which and why.
    Later ops can use "$0", "$1"... = the clip created by op 0, 1...  Times: seconds, "00:01:02:12", "45f", "50%",
    "end-0.5", or a spoken word: "@publish", "@publish.end+0.2" (help(topic="words")); such edits follow the voice when it changes.
    Common: {"op":"add","asset":"a_1","src_in":2,"src_out":6} {"op":"add","text":"Hi","at":1,"duration":3,"position":"lower_third","anim_in":"pop"}
    {"op":"split","at":[3,7.5]} {"op":"trim","clip":"c_1","end":9} {"op":"remove","clip":"c_2","ripple":true} {"op":"move","clip":"c_3","at":4}
    {"op":"set","clip":"c_1","scale":1.2,"text.color":"#FFD60A"} {"op":"keyframe","clip":"c_1","field":"opacity","keys":[[0,0],[1,1,"smooth"]]}
    {"op":"add_effect","clip":"c_1","effect":"glow","params":{...}} {"op":"transition","type":"whip_pan","all_cuts":true}
    {"op":"captions","style":"hormozi"} {"op":"remove_silence"} {"op":"cut_words","phrase":"..."} {"op":"zoom","clip":"c_1","to":1.3,"start":2}
    {"op":"speed_ramp","clip":"c_1","preset":"hero"} {"op":"music","asset":"a_9"} {"op":"sound","name":"whoosh_fast","at":3} {"op":"title","template":"lt_clean","text":"Ana Pop|Chef","at":2}
    Relative to what is there: "scale":"+20%", "x1.5", "gain_db":"-6 dB". help(topic="ops") lists every operation, help(topic="op:trim") shows one, help(topic="styles") has whole looks as ready batches.
    show=[times] returns frames after the edit. The answer lists what was added, changed (old -> new), shifted or removed.
    sequence="all" or a list of ids makes the same edit in every version, as one step: give clips by name (name="logo" when adding them)
    and sizes relative. A version where it does not work stays as it was, and the answer says why."""
    from ..ops import values
    from ..ops.registry import Ed, refuse_bad, run_op
    from ..ops.words import catch_up, whereabouts

    st = eng.store(project)
    if not ops:
        raise UserError("ops is empty")
    with st.lock:
        st.refresh()
        before = st.doc.model_dump(mode="json")
        many = _versions(st.doc, sequence)
        if many and (whole := next((o["op"] for o in ops if isinstance(o, dict) and o.get("op") in WHOLE), None)):
            raise UserError(f"op {whole} works on the whole project, not on each version", "Do it in an edit of its own, without sequence")
        results: dict[str | None, list[Any]] = {}
        warnings: dict[str | None, list[str]] = {}
        skipped: dict[str, str] = {}
        files: dict[Path, str | None] = {}
        made: list[Path] = []
        old: list[set[tuple[str, str]]] = []

        def known() -> set[tuple[str, str]]:
            if not old:
                old.append({q.key for _, _, q in values.everything(Project.model_validate(before))})
            return old[0]

        def batch(doc: Project, sid: str | None) -> None:
            res, said = results.setdefault(sid, []), warnings.setdefault(sid, [])
            last: list[Callable[[Ed], None]] = []
            rides: dict[str, float | None] = {}

            def fresh() -> Ed:
                return Ed(doc, doc.seq(sid or sequence), grab=eng.frames, known=known, last=last, files=files, made=made, rides=rides)  # type: ignore[arg-type]

            for i, o in enumerate(ops):
                ed = fresh()
                try:
                    r = run_op(ed, _refs(o, res))
                except UserError as e:
                    raise UserError(f"op {i} ({o.get('op') if isinstance(o, dict) else o}): {e.message}", e.hint) from None
                res.append(r)
                said += [w for w in ed.warnings if w not in said]
            for do in list(last):
                ed = fresh()
                do(ed)
                refuse_bad(ed)
                said += [w for w in ed.warnings if w not in said]

        class Dry(Exception):
            pass

        names = [str(o.get("op")) for o in ops if isinstance(o, dict)]
        preview: Project | None = None
        followed: dict[str, Any] = {}
        tied = whereabouts(st.doc)
        kept = False
        try:
            with st.edit(label or ", ".join(dict.fromkeys(names))[:120]) as doc:
                if many is None:
                    batch(doc, None)
                for sid in many or []:
                    was = doc.model_copy(deep=True)
                    try:
                        batch(doc, sid)
                    except UserError as e:
                        for k in Project.model_fields:
                            setattr(doc, k, getattr(was, k))
                        skipped[sid] = str(e) if not skipped else e.message
                if many and len(skipped) == len(many):
                    raise UserError(f"No version was changed. {many[0]}: {skipped[many[0]]}" + "".join(f"\n{k}: {v}" for k, v in list(skipped.items())[1:] if v != skipped[many[0]])[:600])
                from ..core.timeline import validate

                followed, late = catch_up(doc, tied, eng.frames)
                warnings.setdefault(None, []).extend(late)
                bad = validate(doc)
                if bad:
                    raise UserError(f"The result would be inconsistent: {'; '.join(bad[:4])}")
                from .names import check as check_names

                check_names(before, doc, known)
                if dry_run:
                    preview = doc.model_copy(deep=True)
                    raise Dry
            kept = True
        except Dry:
            pass
        finally:
            if not kept:
                for f in made:
                    f.unlink(missing_ok=True)
        if kept:
            for f, text in files.items():
                f.unlink(missing_ok=True) if text is None else f.write_text(text)
        after = preview or st.doc
        changes = ds.diff(before, after) if many is None else {}
    seq = after.seq(many[0] if many else sequence)  # type: ignore[arg-type]
    out: dict[str, Any]
    if many is None:
        res = results[None]
        out = {"ok": True, "results": res if len(res) > 1 else res[0], "changes": changes or "NOTHING CHANGED: the timeline is identical to before", "duration": round(seq.end(), 2)}
    else:
        out = {"ok": True, "versions": _each(before, after, [q for q in many if q not in skipped], warnings), **({"not_changed": skipped} if skipped else {})}
    if followed:
        out["followed_their_words"] = followed
    if warnings.get(None):
        out["warnings"] = list(dict.fromkeys(warnings[None]))
    if dry_run:
        out["dry_run"] = "not saved"
    else:
        eng.emit(type="project", project=st.doc.id, rev=st.rev)
    r2 = Out(out)
    if show and many:
        shown = [q for q in many if q not in skipped][:12]
        pics = [[(f"{q} {fmt(t)}", eng.frames(after, q, [t], 480)[0]) for t in [min(seq_time(after, after.seq(q), t), after.seq(q).end()) for t in show[:4]]] for q in shown]
        r2.images.append((jpeg(vis.shelf([x for q in pics for x in q])), "image/jpeg"))
    elif show:
        ts = [seq_time(after, seq, t) for t in show][:24]
        fr = eng.frames(after, seq.id, ts, 1100 if len(ts) == 1 else 640)
        r2.images.append((jpeg(vis.sheet(fr, [fmt(t) for t in ts])), "image/jpeg"))
    return r2


def _with_pictures(d: Any) -> Any:
    """The answer of a tool, with the pictures it made for the agent."""
    if not isinstance(d, dict) or "_pictures" not in d:
        return d
    return Out({k: v for k, v in d.items() if k != "_pictures"}, [(Path(f).read_bytes(), "image/jpeg") for f in d["_pictures"] if Path(f).exists()])


def _each(before: dict[str, Any], after: Project, ids: list[str], warnings: dict[str | None, list[str]]) -> dict[str, Any]:
    """What changed in each version. Versions where the same happened share a line."""
    out: dict[str, Any] = {}
    for q in ids:
        d: Any = ds.diff(before, after, q, names=True) or "nothing changed"
        if warnings.get(q):
            d = {**(d if isinstance(d, dict) else {"changes": d}), "warnings": warnings[q]}
        same = next((k for k, v in out.items() if v == d), None)
        if same is None:
            out[q] = d
        else:
            out = {(f"{k}, {q}" if k == same else k): v for k, v in out.items()}
    return out


def _refs(o: Any, results: list[Any]) -> Any:
    """Replace "$0" with the clip id that op 0 returned."""
    if isinstance(o, dict):
        return {k: _refs(v, results) for k, v in o.items()}
    if isinstance(o, list):
        return [_refs(v, results) for v in o]
    if isinstance(o, str):
        m = re.fullmatch(r"\$(\d+)(?:\.(\w+))?", o)
        if m:
            i = int(m.group(1))
            if i >= len(results):
                raise UserError(f"{o} refers to an op that has not run yet")
            r = results[i]
            if m.group(2):
                return r[m.group(2)]
            for k in ("clip", "still", "cutout", "asset", "sequence"):
                if isinstance(r, dict) and k in r:
                    return r[k]
            for k in ("clips", "new_clips", "audio_clips"):
                if isinstance(r, dict) and r.get(k):
                    return r[k]
            raise UserError(f"Op {i} did not return a clip")
    return o


# --------------------------------------------------------------------------- seeing and hearing


@tool(read_only=True)
def view(eng: Engine, project: str, times: list[Any] | None = None, count: int | None = None, range: list[Any] | None = None, sequence: str | None = None, guides: list[str] = [], scopes: bool = False, clips: list[str] | None = None, size: int | None = None, compare: str | None = None, crop: list[float] | None = None) -> Any:  # noqa: B006
    """See the finished picture, rendered by the same engine as the export. times: exact moments, or spoken words ("@publish"); or count frames across the sequence or
    across range=[from, to] (a dense range, e.g. 12 frames over 0.6 s, shows how motion and transitions flow). guides: thirds, center,
    grid, title_safe, tiktok, reels, shorts (each also as ..._ad), ads, organic, reel_cover (the 3:4 tile of the Instagram profile grid). scopes=true adds waveform, RGB parade, vectorscope, histogram and numbers.
    clips=[ids] renders only those. compare=<snapshot name> puts the older version next to the current one. crop=[x0,y0,x1,y1] 0..1 to
    inspect detail."""
    st = eng.store(project)
    doc = st.doc
    seq = doc.seq(sequence)
    end = seq.end()
    if end <= 0:
        raise UserError("The sequence is empty: nothing to see yet")
    if times:
        ts = [seq_time(doc, seq, t) for t in times][:48]
        late = [t for t in ts if t > end + 1e-6]
        if late:
            raise UserError(f"{late[0]:.2f}s is past the end ({end:.2f}s)")
    else:
        lo, hi = (seq_time(doc, seq, range[0]), seq_time(doc, seq, range[1])) if range else (0.0, end)
        n = max(1, min(48, count or (1 if doc.kind == "photo" else 9)))
        if range and n > 1:
            ts = [lo + (hi - lo) * i / (n - 1) for i in _r(n)]
        else:
            ts = [lo + (hi - lo) * (i + 0.5) / n for i in _r(n)]
    ts = [min(t, max(0.0, end - 1 / seq.fps)) for t in ts]
    n = len(ts)
    w = size or (1400 if n == 1 else 900 if n <= 4 else 640 if n <= 9 else 420)
    if crop:
        w = min(seq.width, round(w / max(0.05, crop[2] - crop[0])))
    fr = eng.frames(doc, seq.id, ts, min(w, seq.width), set(clips) if clips else None, transparent=bool(clips))
    if compare:
        f = st.folder / "snapshots" / f"{re.sub(r'[^a-z0-9]+', '-', compare.lower()).strip('-')}.json"
        if not f.exists():
            raise UserError(f"No snapshot {compare!r}", f"Snapshots: {', '.join(st.snapshots()) or 'none'}")
        old = Project.model_validate_json(f.read_text())
        of = eng.frames(old, seq.id if seq.id in old.sequences else None, [min(t, max(0.0, old.seq().end() - 0.02)) for t in ts], min(w, seq.width))
        fr = [x for a, b in zip(of, fr) for x in (a, b)]
        labels = [q for t in ts for q in (f"{fmt(t)} {compare}", f"{fmt(t)} now")]
    else:
        labels = [fmt(t) for t in ts]
    if guides:
        fr = [vis.guides(vis.over_checker(x), guides) for x in fr]
    if crop:
        fr = [np.ascontiguousarray(x[int(crop[1] * x.shape[0]) : int(crop[3] * x.shape[0]), int(crop[0] * x.shape[1]) : int(crop[2] * x.shape[1])]) for x in fr]
    active = {fmt(t): [c.id for tr in seq.tracks if tr.type == "video" for c in tr.clips if c.start <= t < c.end] for t in ts} if n <= 12 else None
    r = Out({"times": [round(t, 3) for t in ts], "duration": round(end, 2), **({"clips_on_screen": active} if active else {})})
    lim = 1560 if n > 1 or compare else 1400
    r.images.append((jpeg(vis.sheet(fr, labels, lim, 1560, 2 if compare else None), 86), "image/jpeg"))
    if scopes:
        pic, stats = vis.scopes(vis.over_checker(fr[0]))
        r.data["levels"] = stats
        r.images.append((png(pic), "image/png"))
    if eng._renderers.get(doc.id) and eng._renderers[doc.id].warnings:
        r.data["warnings"] = sorted(eng._renderers[doc.id].warnings)
    return r


@tool(read_only=True)
def listen(eng: Engine, project: str, start: Any = 0, end: Any = None, sequence: str | None = None, stems: bool = True, clarity: bool = False, surround: bool = False) -> Any:
    """Hear the mix with your eyes: waveform of the mix and of every track, spectrogram, spoken words underneath, loudness, peaks, silences
    and how far the voice sits above the music. Zoom in with start/end to judge cuts, fades and hits. clarity=true transcribes the finished
    mix and lists the lines a listener may not understand over music and effects. surround=true adds the levels of the six 5.1 channels."""
    from ..audio.engine import AudioEngine, measure, voice_over_music
    from ..audio.source import SR

    st = eng.store(project)
    seq = st.doc.seq(sequence)
    if seq.end() <= 0:
        raise UserError("Nothing on the timeline yet, so there is nothing to hear", "Add clips first; view and listen show the result")
    m = AudioEngine(st.doc).mix(seq, stems=True)
    a = seq_time(st.doc, seq, start)
    b = seq_time(st.doc, seq, end) if end is not None else seq.end()
    if b - a < 0.05:
        raise UserError("The range is empty")
    i, j = int(a * SR), int(b * SR)
    x = m.master[i:j]
    if not np.any(m.master):
        raise UserError("The mix is silent", "Add music, sound effects or clips with sound, or check for muted tracks")
    ws = [(w.t0, w.t1, w.text) for w in tx.timeline_words(st.doc, seq) if w.t1 > a and w.t0 < b]
    names = {t.id: f"{t.id} {t.name}" for t in seq.tracks}
    img = vis.waveform(x, {k: v[i:j] for k, v in m.stems.items()} if stems else {}, SR, a, ws if len(ws) <= 140 else [], names=names)
    hop = SR // 20
    lv = np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop, 2) ** 2).mean((1, 2)))
    q = lv < 10 ** (-50 / 20)
    sil, k = [], 0
    while k < len(q):
        e = k
        while e < len(q) and q[e]:
            e += 1
        if (e - k) / 20 >= 0.4:
            sil.append([round(a + k / 20, 2), round(a + e / 20, 2)])
        k = max(e, k + 1)
    d: dict[str, Any] = {"sequence": seq.id, "range": measure(x), "whole_mix_lufs": m.lufs, "silences": sil[:20], "tracks": {names[k2]: {"rms_db": round(20 * math.log10(float(np.sqrt((v[i:j] ** 2).mean())) + 1e-9), 1), "peak_db": round(20 * math.log10(float(np.abs(v[i:j]).max(initial=0)) + 1e-9), 1)} for k2, v in m.stems.items()}}
    gap = voice_over_music(m, [(p, q) for p, q, _ in ws])
    if gap is not None:
        d["voice_over_music_db"] = gap
    if m.warnings:
        d["warnings"] = m.warnings
    if surround:
        from ..audio.surround import CHANNELS, fold_down

        six = AudioEngine(st.doc).mix(seq, surround=True)
        lv = lambda v: round(20 * math.log10(float(np.sqrt((v**2).mean())) + 1e-9), 1)  # noqa: E731
        d["surround"] = {"rms_db": {c: lv(six.master[i:j, k]) for k, c in enumerate(CHANNELS)}, "lufs": six.lufs, "played_in_stereo_lufs": measure(fold_down(six.master[i:j]))["lufs"]}
    if clarity:
        d["clarity"] = eng.wait(eng.submit("clarity", "listen back to the mix", lambda j: _clarity(eng, x, [w for w in tx.timeline_words(st.doc, seq) if w.t1 > a and w.t0 < b], a, j), st.doc.id, light=True), 240)
    return Out(d, [(png(img), "image/png")])


def _clarity(eng: Engine, mix: np.ndarray, words: list[Any], t0: float, j: JobState) -> dict[str, Any]:
    """Transcribe the mix without telling the recogniser what to expect, and compare with what is being said."""
    from difflib import SequenceMatcher

    from ..ai.registry import Job, check_params, get
    from ..audio.source import write_wav
    from ..core.paths import cache_dir
    from ..library.captions import spoken
    from ..media.probe import probe

    if not words:
        raise UserError("No transcribed speech in this range", "Run media_transcribe on the clips first")
    f = write_wav(cache_dir("clarity") / f"{j.id}.wav", mix)
    try:
        t = get("transcribe")
        res = t.fn(Job(out=cache_dir("clarity"), on_progress=lambda p, m: eng.update(j, p, m), is_cancelled=j.cancel.is_set), probe(str(f)), check_params(t, {}))
    finally:
        Path(f).unlink(missing_ok=True)
    want, got = [spoken(w.text) for w in words], [spoken(w["text"]) for w in (res.transcript or {}).get("words", [])]
    ok, unclear = 0, []
    for tag, i0, i1, j0, j1 in SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if tag == "equal":
            ok += i1 - i0
        elif i1 > i0:
            unclear.append({"at": fmt(words[i0].t0), "said": " ".join(w.text for w in words[i0:i1]), "heard": " ".join(got[j0:j1]) or "(nothing)"})
    del t0
    return {"understood": f"{ok / len(want):.0%} of {len(want)} words", "unclear": unclear[:20], "note": "Names and mumbled source audio count as unclear too; compare with the original before changing the mix."}


@tool(read_only=True)
def check(eng: Engine, project: str, sequence: str | None = None, platform: Literal["tiktok", "reels", "shorts", "organic", "tiktok_ad", "reels_ad", "shorts_ad", "ads", "app_store"] | None = None, wait: float = 240) -> Any:
    """Review the sequence before export: gaps, flashes, black, empty or frozen picture, text off canvas, over faces, over other text or under
    app buttons, unreadable or too-fast text, tiny text inside recordings, speech that is cut off, leftovers of sounds, cuts inside words,
    clipping, wrong loudness, music too loud under speech, soft enlarged footage, jump cuts, loops that jump, and the pace of short vertical
    videos against measured targets. platform: tiktok, reels, shorts = a normal post there; tiktok_ad, reels_ad, shorts_ad, ads = it runs as an ad,
    whose text and button cover much more of the picture. "app_store" holds the video against the rules for app previews (size, length, frame at 5 s).
    Long timelines return a job id. For finished files and store pictures: store(what="check", input=<folder>)."""
    from .qa import check as run

    st = eng.store(project)
    doc = st.doc.model_copy(deep=True)
    seq = doc.seq(sequence)
    return eng.wait(eng.submit("check", f"check {doc.name}", lambda j: run(eng, doc, seq, platform), doc.id, light=True), wait)


# --------------------------------------------------------------------------- catalogue


@tool(read_only=True)
def catalog(eng: Engine, kind: Literal["all", "effects", "transitions", "generators", "luts", "animations", "caption_styles", "titles", "fonts", "audio_effects", "sfx", "music_styles", "media_tools", "export_presets", "blend_modes", "easings", "speed_ramps", "layouts", "models", "voices", "templates", "places", "store_designs", "video_styles"] = "all", query: str | None = None, id: str | None = None, category: str | None = None, preview: bool = False, on: str | None = None, limit: int = 60) -> Any:
    """Everything that can be used in edits. Without filters: categories and counts. query searches names, descriptions and tags, in every
    kind when none is given; category narrows; id gives all parameters with ranges and presets. preview=true renders pictures of the matches (effects, looks,
    transitions, generators, caption styles, animations, titles, fonts, store designs, video styles); on="<project>:<time>" previews them on your own
    footage. video_styles are whole looks with their steps: help("style:<id>")."""
    from .catalog import run

    return run(eng, kind, query, id, category, preview, on, limit)


# --------------------------------------------------------------------------- output


@tool()
def export(eng: Engine, project: str, preset: str = "h264", path: str | None = None, sequence: str | None = None, range: list[Any] | None = None, options: dict[str, Any] = {}, versions: list[dict[str, Any]] | Literal["all", "languages"] | None = None, stems: Literal["bus", "track"] | None = None, wait: float = 240) -> Any:  # noqa: B006
    """Render to a file. preset: h264, h264_fast, hevc, prores, prores_4444 (alpha), webm_alpha, gif, tiktok, reels, shorts, youtube,
    youtube_4k, x, linkedin, whatsapp, discord_10mb, hdr10, draft, wav, mp3, podcast, png_sequence... (catalog kind="export_presets").
    path: file or folder; default is the project's exports folder. options: crf, height, fps, target_mb, lufs, audio_channels ("5.1"),
    subtitles (soft tracks, one per captioned language), metadata... Unchanged parts are reused from cache, so exporting again after a small
    edit is quick. Returns facts measured from the file. versions: several files in one job, [{"sequence": "vertical", "preset": "tiktok"},
    {"preset": "youtube", "options": {...}}], "all" for every sequence, or "languages" for every language version and its original; each may set its own
    "path" (file or folder). stems="bus" or "track": separate WAVs for a sound mix instead.
    preset="landing" makes everything a web page needs from a loop: silent MP4 + WebM for desktop and phone, stills, HTML."""
    st = eng.store(project)
    doc = st.doc.model_copy(deep=True)
    base: dict[str, Any] = {"sequence": sequence, "preset": preset, "options": options, "range": range}
    if versions == "all":
        jobs_ = [{**base, "sequence": s.id} for s in doc.sequences.values() if s.end() > 0]
    elif versions == "languages":
        inside = {c.sequence for s in doc.sequences.values() for t in s.tracks for c in t.clips if c.sequence}
        from_ = {s.version_of["sequence"] for s in doc.sequences.values() if s.version_of}
        jobs_ = [{**base, "sequence": s.id} for s in doc.sequences.values() if s.end() > 0 and s.id not in inside and (s.version_of or s.id in from_) and sequence in (None, s.id, (s.version_of or {}).get("sequence"))]
        if not jobs_:
            raise UserError("There are no language versions yet", 'interchange(action="export", path="<folder>", options={"texts": ["en"]}) writes the texts to translate')
    else:
        jobs_ = [{**base, **v} for v in versions or [{}]]
        for v in versions or []:
            if bad := set(v) - {*base, "path"}:
                raise UserError(f"A version has no field {', '.join(sorted(bad))}", "Fields: sequence, preset, path, options, range")
    folder = st.folder / "exports"
    _blame(eng, {"project": doc.id}, {str(doc.seq(q["sequence"]).id) for q in jobs_})
    if preset == "landing" and not versions:
        from ..render.landing import deliver, options as landing_options, parts

        seq = doc.seq(sequence)
        parts(doc, seq, landing_options(options))  # what is wrong with the request is said before the work starts
        if range:
            raise UserError("The landing export takes a whole sequence", "Trim it, or op make_loop(duration=7)")
        to = Path(path).expanduser() if path else folder / "landing"
        if to.suffix:
            raise UserError("The landing export writes several files: give a folder as path")
        return eng.wait(eng.submit("export", f"landing files of {doc.name}", lambda j: deliver(doc, seq, to, options, lambda f, m: eng.update(j, f, m), j.cancel.is_set), doc.id, heavy=True), wait)
    if stems:
        seq = doc.seq(sequence)
        from ..render.export import export_stems

        to = Path(path).expanduser() if path else folder / "stems"
        if to.suffix:
            raise UserError("Stems are several files: give a folder as path")
        return eng.wait(eng.submit("export", f"stems of {doc.name}", lambda j: {"sequence": seq.id, **export_stems(doc, seq, to, f"{doc.id}{'' if seq.id == 'main' else '-' + seq.id}", stems, options.get("lufs"))}, doc.id, heavy=True), wait)
    plans = [_plan(doc, v, folder, path, len(jobs_) > 1) for v in jobs_]
    taken = [p["dest"] for p in plans]
    if len(set(taken)) < len(taken):
        raise UserError("Two versions would write the same file", "Give them different presets, sequences or paths")

    def go(j: JobState) -> Any:
        done = []
        for i, p in enumerate(plans):
            share = lambda f, m, i=i: eng.update(j, (i + f) / len(plans), m if len(plans) == 1 else f"{i + 1} of {len(plans)}: {m}")  # noqa: E731
            done.append(_export_one(eng, doc, p, share, j))
        return done[0] if versions is None else {"files": done}

    return eng.wait(eng.submit("export", f"export {doc.name} ({', '.join(dict.fromkeys(p['preset'] for p in plans))})", go, doc.id, heavy=True), wait)


def _plan(doc: Project, v: dict[str, Any], folder: Path, path: str | None, many: bool) -> dict[str, Any]:
    """Everything that can be wrong with one export is found before the first one starts."""
    from ..render.export import PRESETS, resolve_options

    seq = doc.seq(v["sequence"])
    if seq.end() <= 0:
        raise UserError(f"Sequence {seq.id!r} is empty: nothing to export")
    resolve_options(seq, v["preset"], v["options"])
    name = f"{doc.id}{'' if seq.id == 'main' else '-' + seq.id}-{v['preset']}.{PRESETS[v['preset']]['ext']}"
    where = v.get("path") or path
    p = Path(where).expanduser() if where else folder
    if where and p.suffix and not p.is_dir():
        if many and not v.get("path"):
            raise UserError("Several versions need a folder as path, or a path for each version")
        dest = p
    else:
        dest = p / name
    r = v["range"]
    lo, hi = (seq_time(doc, seq, r[0]), seq_time(doc, seq, r[1])) if r else (0.0, None)
    return {"seq": seq, "preset": v["preset"], "options": v["options"], "dest": str(dest), "lo": lo, "hi": hi}


def _export_one(eng: Engine, doc: Project, q: dict[str, Any], tell: Callable[[float, str], None], j: JobState) -> dict[str, Any]:
    from ..render.export import export as run
    from ..render.export import picture_differs, resolve_options
    from . import qa

    seq, preset, options, lo = q["seq"], q["preset"], q["options"], q["lo"]
    wrong = qa.before_export(eng, doc, seq, lo, q["hi"])
    r = run(doc, seq.id, q["dest"], preset, options, lo, q["hi"], tell, j.cancel.is_set)
    p = resolve_options(seq, preset, options)
    if "video" in r and not p.get("hdr") and p["codec"] != "vp9":  # success is what the file shows, not what the renderer says
        n = max(1, round(r["duration"] * p["out_fps"]))
        ts = sorted({min(n - 1, int(n * (i + 0.5) / 6)) / p["out_fps"] for i in range(6)})
        want = lambda t, w: eng.frames(doc, seq.id, [x + lo for x in t], w, transparent=bool(p.get("alpha")))  # noqa: E731
        bad = picture_differs(r["path"], ts, want)
        if bad:
            r = run(doc, seq.id, q["dest"], preset, options, lo, q["hi"], tell, j.cancel.is_set, use_cache=False)
            bad = picture_differs(r["path"], ts, want)
        if bad:
            raise UserError(f"The exported picture does not match the timeline at {', '.join(str(x['at']) + ' s' for x in bad)}", f"The file is at {r['path']}. This is a bug in Framewright: compare view() at those times with the file")
        r["picture_checked"] = f"{len(ts)} frames of the file match the timeline"
    eng.emit(type="export", project=doc.id, path=r["path"])
    r = {"sequence": seq.id, **({"errors": wrong, "note": "The file is written, but it has these errors: fix them and export again"} if wrong else {}), **r}
    if preset in ("tiktok", "reels", "shorts") and seq.width >= seq.height:
        others = [s.id for s in doc.sequences.values() if s.width < s.height]
        r["warnings"] = [*r.get("warnings", []), f"{preset} is made for vertical video, but this file is {seq.width}x{seq.height}" + (f"; vertical sequences here: {', '.join(others)}" if others else "")]
    return r


@tool()
def export_still(eng: Engine, project: str, path: str | None = None, time: Any = 0, sequence: str | None = None, width: int | None = None, quality: int = 92, transparent: bool = False, dpi: int | None = None, guides: list[str] = [], sequences: list[str] | Literal["all"] | None = None, template: str | None = None, rows: Any = None, sizes: list[str] | None = None, pictures: list[str] | None = None, max_mb: float | None = None, wait: float = 240) -> Any:  # noqa: B006
    """Save one frame as an image: photo projects, thumbnails, posters. path ends in .png .jpg .webp .heic .avif .tiff .pdf.
    width scales up or down from the canvas. transparent=true keeps alpha (hides the background colour). guides (as in view) are drawn on
    the returned preview only, never into the file; ["reel_cover"] also shows the cover as the small 3:4 tile of an Instagram profile.
    Many in one call: sequences=[...] or "all" gives one picture each; template="card" with rows (.csv, .json or a list) one per row, without
    adding sequences to the project. path is then a folder or a pattern: "out/{lang}/{nn}-{name}.png" (name, n, nn, size, w, h, columns).
    sizes=["og_image","instagram_grid","steam_header","1200x800"] also lays every design out in those shapes (places: catalog(kind="places")).
    A path ending in .pdf makes one file with a page for each sequence, row or picture (pictures=[files or assets]), for example a LinkedIn
    carousel; plain text stays real text. max_mb limits the weight."""
    from ..media.images import save_image

    st = eng.store(project)
    if sequences or template or rows is not None or sizes or pictures or max_mb or (path and path.lower().endswith(".pdf") and not (width or guides or transparent)):
        from .stills import series

        if width or guides:
            raise UserError("width and guides belong to a single still", "sizes=[\"1200x800\"] sets the size of several; look at one with view(guides=[...])")
        r, pics = series(eng, st, path, time, sequences or ([st.doc.seq(sequence).id] if not template and not pictures else None), template, rows, sizes, pictures, quality, transparent, dpi, max_mb, wait)
        return Out(r, pics)
    seq = st.doc.seq(sequence)
    t = seq_time(st.doc, seq, time)
    doc = st.doc
    if width and width > seq.width:
        k = width / seq.width
        a = eng.on_gpu(lambda: eng._renderer(doc, seq).rgba(t, k, seq.id, None, transparent))
    else:
        a = eng.frames(doc, seq.id, [t], width, transparent=transparent)[0]
    dest = Path(path).expanduser() if path else st.folder / "exports" / f"{doc.id}-{t:.2f}.png"
    keep_sources(st.doc, dest)
    p = save_image(a.astype(np.float32) / 255, str(dest), quality, dpi=dpi)
    shown = vis.over_checker(vis.fit(np.ascontiguousarray(a), 900, 900))
    pics = [(jpeg(vis.guides(shown, guides) if guides else shown), "image/jpeg")]
    if "reel_cover" in guides:
        pics.append((jpeg(vis.over_checker(vis.on_grid(a)), 90), "image/jpeg"))
    return Out({"path": p, "size": f"{a.shape[1]}x{a.shape[0]}", "kb": round(Path(p).stat().st_size / 1000)}, pics)


@tool()
def store(eng: Engine, what: Literal["screenshots", "icons", "check", "sizes"], project: str | None = None, screens: list[dict[str, Any] | str] | None = None, design: str = "clean", languages: list[str] | None = None, sizes: list[str] | None = None, mark: str | None = None, input: str | None = None, output: str | None = None, options: dict[str, Any] = {}, wait: float = 240) -> Any:  # noqa: B006
    """Pictures for the App Store, Google Play and other listings.
    screenshots: finished pictures in every size and language, each laid out for its shape with the right device around the screen, in folders
    that fastlane uploads, with a contact sheet. screens=[{"shot":"a_1","title":{"en":"Your *whole week* planned","ro":"..."},"line":{...}}];
    shot: asset, file, label of a still from record, or {"phone":{"en":"a_1","ro":"a_2"},"tablet":"a_7"}; *stars* mark the words in colour. Left out: all
    stills with the tag "shot". design: clean, poster, flow (panorama across the pictures), editorial, night, pop, plain (catalog(kind="store_designs",
    preview=true)). sizes: app_store, google_play (default both), or places such as app_store_ipad, og_image, product_hunt_gallery, 1290x2796.
    options: colors, fonts, app, logo, background, metal, status_bar, hero, format; brand kit colours and fonts are used by themselves.
    icons: iOS (light, dark, tinted), Android adaptive, Google Play, favicon, web app and splash from one mark="logo.svg". options: background, scale, small, name, for.
    check: looks through the folder input= for wrong sizes, transparency, weight, number, missing languages and app previews.
    sizes: every place with its size and rules, sizes=[...] for some. help(topic="store") has more."""
    from .stills import store as run

    r, pics = run(eng, what, project, screens, design, languages, sizes, mark, input, output, options, wait)
    return Out(r, pics)


@tool()
def jobs(eng: Engine, action: Literal["list", "wait", "cancel", "get"] = "list", job: str | None = None, seconds: float = 240) -> Any:
    """Long work: list it, wait for a result, or cancel."""
    if action == "list":
        return {"jobs": [{k: v for k, v in j.public().items() if k != "result"} for j in list(eng.jobs.values())[-20:]]}
    j = eng.jobs.get(job or "")
    if j is None:
        raise UserError(f"No job {job!r}")
    if action == "cancel":
        j.cancel.set()
        j.done.wait(10)
        return j.public()
    if action == "wait":
        return _with_pictures(eng.wait(j, seconds))
    return j.public()


@tool()
def interchange(eng: Engine, project: str, action: Literal["export", "import"], path: str, sequence: str | None = None, options: dict[str, Any] = {}) -> Any:  # noqa: B006
    """Exchange with other editors, by file extension. export: .fcpxml (Final Cut Pro, DaVinci Resolve), .xml (Premiere Pro), .otio,
    .edl, .srt/.vtt/.ass/.ttml/.txt subtitles, .csv markers, .cube (options.look = a look id, or options.clip = a clip id
    for its own grade; input=true includes the log conversion), .zip (whole project with its media).
    .psd (layers). import: .fcpxml, .xml, .otio, .edl, .psd into a new sequence; .srt/.vtt/.ass as captions; .zip projects.
    options: flatten (true or [clip ids]: render what the format cannot express to ProRes and reference that), track, list ("markers" or
    "shots" for .csv), trim + handles (.zip with only the used parts), all_media; import: media_folders (where to look for missing files),
    name, fps, style, at. The reply lists what could not be carried over.
    Other languages: export(path="<folder>", options={"texts": ["en", "de"]}) writes every text of the project (titles, captions, charts, pages, labels) into one
    .json and one .csv per language; import(path="<folder or file>", options={"texts": true}) makes a sequence for each (help("languages"))."""
    from ..interchange import dispatch

    return dispatch.run(eng, project, action, path, sequence, options)


# --------------------------------------------------------------------------- one-shot helpers


@tool()
def photo(eng: Engine, input: str | list[str], output: str | None = None, edits: list[dict[str, Any]] = [], preset: str | None = None, view_only: bool = False) -> Any:  # noqa: B006
    """Edit photos in one call, no project needed. input: file, folder, glob or list (batch: same edits on all; output is then a folder).
    edits run in order, e.g. {"do":"auto"} {"do":"adjust","exposure":0.4,"highlights":-30,"shadows":20,"temperature":8,"vibrance":15}
    {"do":"crop","aspect":"4:5","focus":"subject"} {"do":"straighten"} {"do":"look","name":"...","amount":0.7} {"do":"effect","type":"...","params":{}}
    {"do":"remove_background","replace":"#FFFFFF"} {"do":"retouch","skin":0.4} {"do":"inpaint","box":[x0,y0,x1,y1]} {"do":"upscale","factor":2}
    {"do":"resize","width":1600} {"do":"text","text":"SALE",...} {"do":"watermark","image":"logo.png"} {"do":"convert","format":"webp","quality":85}
    {"do":"replace_sky","sky":"golden"} {"do":"metadata","creator":"..."} {"do":"convert","color_space":"p3"}; {"do":"cull"} on a folder ranks and
    groups the shoot. Own recipes: save_preset, import_preset (Lightroom .xmp).
    help(topic="photo") lists all. For layered work create a photo project instead."""
    from ..photo import oneshot

    r = oneshot.run(eng, input, output, edits, preset, view_only)
    if isinstance(r.data, dict) and not any(isinstance(e, dict) and e.get("do") == "hide_private" for e in edits):
        r.data |= privacy.originals(input)
    return r


@tool()
def quick(eng: Engine, action: Literal["info", "trim", "concat", "convert", "extract_audio", "replace_audio", "gif", "frame", "speed", "resize", "rotate", "contact_sheet", "loop_check"], input: str | list[str], output: str | None = None, options: dict[str, Any] = {}) -> Any:  # noqa: B006
    """Simple file jobs without a project. options: trim {start, end, exact}, convert {preset}, gif {start, end, width, fps}, frame {time},
    speed {factor}, resize {width, height}, rotate {degrees}, replace_audio {audio, keep_original_db}, contact_sheet {count}, loop_check
    (does the end lead into the start?)."""
    from .quick import run

    r = run(eng, action, input, output, options)
    if action not in ("info", "extract_audio", "loop_check") and isinstance(d := r.data if isinstance(r, Out) else r, dict):
        d |= privacy.originals(input)
    return r


@tool(read_only=True)
def help(eng: Engine, topic: str = "start") -> Any:  # noqa: A001
    """How to use Framewright well. Asked to make a video: make (what is made here, what comes from elsewhere), styles (whole looks), style:<id>.
    topic: the job in your own words ("carousel", "app store screenshots", "client changes", "weekly numbers") gives a short recipe; or start, ops (by task), op:<name>, clip_fields, text, captions, animation, colour, audio, masks, tracking, html, glsl,
    record, words, photo, store (app stores, icons, listings), stills, sizes, recipes, taste, export, troubleshooting."""
    from .guide import get

    return get(topic)


@tool()
def viewer(eng: Engine, project: str | None = None, open_browser: bool = False, done: list[str] | None = None, reply: str | None = None, pictures: bool = True) -> Any:
    """The live viewer in the browser, where the person watches the timeline, plays previews and points at things. Returns its address and, for a
    project, what they point at: pointing_at (the clip, moment or place they have selected right now) and notes they left, each with sequence, time,
    clip, point in canvas pixels and a frame with a ring at that place. Call it whenever they say "this one", "here" or "look at my notes".
    done=["n_1"] marks notes as dealt with, reply says in a sentence what you changed; the person sees both beside the note."""
    import os
    import webbrowser

    from . import pointing

    if (done or reply) and not project:
        raise UserError("Name the project whose notes are done")
    if reply and not done:
        raise UserError("reply belongs to a note", 'done=["n_1"], reply="made it larger"')
    if project and done:
        st = eng.store(project)
        for n in done:
            pointing.change(st, n, "done", reply)
        eng.emit(type="notes", project=st.doc.id)
    url = f"http://127.0.0.1:{os.environ.get('FRAMEWRIGHT_PORT', '4756')}/" + (f"#/p/{eng.store(project).doc.id}" if project else "")
    if open_browser:
        webbrowser.open(url)
    if not project:
        return {"url": url}
    d, ims = pointing.report(eng, eng.store(project), pictures and not done)
    return Out({"url": url, **d}, [(jpeg(a), "image/jpeg") for a in ims])


