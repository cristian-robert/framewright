"""The warm part of the daemon: one GPU thread for frames, a pool for long jobs."""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import io
import json
import os
import secrets
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..core.errors import UserError
from ..core.model import Project, Sequence
from ..core.paths import cache_dir, projects_dir
from ..core.store import Library, ProjectStore
from ..media.shown import bare, file, inherited, mark, shown
from ..render.covers import stamp


IDLE = 240.0  # seconds without a job after which models are let go


@dataclass
class JobState:
    id: str
    kind: str
    title: str
    project: str | None = None
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict[str, Any]:
        d: dict[str, Any] = {"job": self.id, "kind": self.kind, "title": self.title, "status": self.status, "project": self.project}
        if self.status in ("queued", "running"):
            ran = time.time() - (self.started or self.created)
            d |= {"progress": round(self.progress, 3), "message": self.message, "running_for": round(ran, 1)}
            if self.status == "running" and 0.02 < self.progress < 1 and ran > 5:
                d["about_left"] = fmt_wait(ran * (1 - self.progress) / self.progress)
        if self.status == "done":
            d["result"] = self.result
        if self.error:
            d["error"] = self.error
        return d


def fmt_wait(s: float) -> str:
    return f"{max(5, round(s / 5) * 5)} s" if s < 90 else f"{round(s / 60)} min"


class Engine:
    def __init__(self) -> None:
        self.library = Library()
        self.gl = ThreadPoolExecutor(1, thread_name_prefix="gpu")
        self.pool = ThreadPoolExecutor(int(os.environ.get("FRAMEWRIGHT_JOBS", "3")), thread_name_prefix="job")
        self.light = ThreadPoolExecutor(2, thread_name_prefix="light")  # reviews never queue behind slow AI tools
        self.heavy = threading.Semaphore(1)  # exports use every core already
        self.jobs: OrderedDict[str, JobState] = OrderedDict()
        self.lock = threading.RLock()
        self._gpu: Any = None
        self._renderers: OrderedDict[str, Any] = OrderedDict()
        self._feat: OrderedDict[str, Any] = OrderedDict()
        self.listeners: list[Callable[[dict[str, Any]], None]] = []

    # ---- events for the viewer

    def emit(self, **ev: Any) -> None:
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:
                self.listeners.remove(fn)

    # ---- projects

    def store(self, pid: str) -> ProjectStore:
        return self.library.get(pid)

    # ---- frames

    def on_gpu(self, fn: Callable[..., Any], *a: Any, timeout: float = 300) -> Any:
        fut: Future[Any] = self.gl.submit(fn, *a)
        return fut.result(timeout)

    def _renderer(self, doc: Project, seq: Sequence) -> Any:
        from ..render.compositor import Renderer
        from ..render.gl import GPU

        if self._gpu is None:
            self._gpu = GPU()
        r = self._renderers.pop(doc.id, None)
        if r is None:
            r = Renderer(self._gpu, doc)
            while len(self._renderers) >= 3:
                _, old = self._renderers.popitem(last=False)
                old.close()
        self._renderers[doc.id] = r
        r.set_doc(doc)
        r.reg.load()
        r.audio = self.reactive(doc, seq)
        return r

    def reactive(self, doc: Project, seq: Sequence) -> Any:
        """Audio envelopes, only when something on screen listens to them."""
        from ..render import sound

        if not sound.wanted(doc, seq):
            return None
        key = sound.stamp(doc, seq)
        if key not in self._feat:
            self._feat[key] = sound.hear(doc, seq)
            while len(self._feat) > 6:
                self._feat.popitem(last=False)
        return self._feat[key]

    def frames(self, doc: Project, seq_id: str | None, times: list[float], width: int | None = None, only: set[str] | None = None, transparent: bool = False) -> list[np.ndarray]:
        """RGBA8 frames at sequence times."""
        seq = doc.seq(seq_id)
        from ..render.html import prepare

        prepare(doc, seq)

        def go() -> list[np.ndarray]:
            r = self._renderer(doc, seq)
            k = min(1.0, (width or seq.width) / seq.width)
            end = max(0.0, seq.end() - 1 / seq.fps)  # the last frame; half a frame later may round to one that does not exist
            return [r.rgba(min(max(0.0, t), end), k, seq.id, only, transparent) for t in times]

        return self.on_gpu(go)

    # ---- jobs

    def submit(self, kind: str, title: str, fn: Callable[[JobState], Any], project: str | None = None, heavy: bool = False, light: bool = False) -> JobState:
        j = JobState(id=f"j_{secrets.token_hex(3)}", kind=kind, title=title, project=project)
        with self.lock:
            self.jobs[j.id] = j
            while len(self.jobs) > 200:
                old = next(iter(self.jobs))
                if self.jobs[old].status in ("queued", "running"):
                    break
                self.jobs.pop(old)

        def run() -> None:
            mine = False
            if heavy:
                j.message = "waiting for another export"
                while not (mine := self.heavy.acquire(timeout=0.5)):
                    if j.cancel.is_set():
                        break
            try:
                if j.cancel.is_set():
                    j.status = "cancelled"
                    return
                j.status, j.started, j.message = "running", time.time(), ""
                self.emit(type="job", **j.public())
                j.result = fn(j)
                j.status, j.progress = "done", 1.0
            except UserError as e:
                j.status, j.error = ("cancelled" if j.cancel.is_set() else "failed"), str(e)
            except Exception as e:
                from ..ai.registry import Cancelled

                if isinstance(e, Cancelled) or j.cancel.is_set():
                    j.status = "cancelled"
                else:
                    import traceback

                    traceback.print_exc()
                    j.status, j.error = "failed", f"{type(e).__name__}: {e}"
            finally:
                if mine:
                    self.heavy.release()
                j.finished = time.time()
                j.done.set()
                self.emit(type="job", **j.public())
                idle = threading.Timer(IDLE, self._let_go)
                idle.daemon = True
                idle.start()

        # values a caller gave for this call only (keys) are visible to the job, and to nothing else
        (self.light if light else self.pool).submit(contextvars.copy_context().run, run)
        return j

    def _let_go(self) -> None:
        """Give the memory of the speech models back when nothing has run for a while; the engine itself runs for days."""
        with self.lock:
            if any(q.status in ("queued", "running") or (q.finished or 0) > time.time() - IDLE + 1 for q in self.jobs.values()):
                return
        if m := sys.modules.get("framewright.ai._speech_models"):
            m.unload()

    def stop_jobs(self, seconds: float = 6) -> None:
        """Before the engine ends: recorders and encoders are other programs, which would go on without it."""
        with self.lock:
            open_ = [q for q in self.jobs.values() if q.status in ("queued", "running")]
        for q in open_:
            q.cancel.set()
        until = time.time() + seconds
        for q in open_:
            q.done.wait(max(0.0, until - time.time()))

    def update(self, j: JobState, frac: float, msg: str) -> None:
        j.progress, j.message = frac, msg
        self.emit(type="progress", job=j.id, progress=round(frac, 3), message=msg)

    def wait(self, j: JobState, seconds: float) -> dict[str, Any]:
        """Result when it finishes in time, else where it stands."""
        j.done.wait(seconds)
        if j.status == "failed":
            raise UserError(j.error or "job failed")
        if j.status == "done":
            return j.result if isinstance(j.result, dict) else {"result": j.result}
        d = j.public()
        if j.status in ("queued", "running"):
            d["next"] = f"Still working. Call jobs(action='wait', job='{j.id}') to get the result."
        return d

    # ---- media tools

    def run_tool(self, st: ProjectStore | None, tool_id: str, asset_id: str | None, params: dict[str, Any], j: JobState) -> dict[str, Any]:
        """Run (or reuse) a media tool and attach what it made to the project."""
        from ..ai.registry import Job, NewAsset, Result, check_params, get
        from ..core import transcript as tx
        from ..core.model import new_id
        from ..media.probe import probe

        tool = get(tool_id)
        p = check_params(tool, params)
        if st:  # ids work wherever a tool wants a file or a motion track
            for k, v in p.items():
                if not isinstance(v, str) or not v:
                    continue
                if k in ("mask", "reference") and not Path(v).expanduser().exists():
                    p[k] = file(shown(st.doc, st.doc.asset(v)))
                elif k == "track":
                    if v not in st.doc.tracks_data:
                        raise UserError(f"No motion track {v!r}", f"Tracks: {', '.join(st.doc.tracks_data) or 'none yet, run media_tool track'}")
                    p[k] = st.doc.tracks_data[v]
        if st and "pronounce" in tool.params:
            from ..ai._speech_spoken import join_books

            p["pronounce"] = join_books(st.doc.brand.get("pronounce"), p["pronounce"]) or None
        if st and tool.id == "tts" and not p["voice"]:
            p["voice"] = st.doc.brand.get("voices")
        asset = st.doc.asset(asset_id) if st and asset_id else None
        kinds = {k.strip() for k in tool.kind.split(",")}
        if asset is None and "none" not in kinds:
            raise UserError(f"{tool.id} needs an asset")
        if asset is not None and "any" not in kinds and "none" not in kinds:
            k = "video" if asset.kind == "matte" else asset.kind
            if k not in kinds and not (k == "video" and "audio" in kinds and asset.has_audio):
                raise UserError(f"{tool.id} works on {tool.kind}, and {asset.id} is {asset.kind}")
        if asset is not None:  # sound has no covers; what only measures may see the file as it is; everything else gets it covered
            why = tool.bare or ("only its sound" if "audio" in kinds else "")
            asset = bare(asset, why) if why else shown(st.doc if st else None, asset)
            if st and tool.id == "hide_private":  # what a relative was searched for is private here too
                more = inherited(st.doc, asset)
                hide = [*([p["words"]] if isinstance(p["words"], str) else p["words"] or [])]
                p["words"] = [*hide, *(w for w in more.get("words", []) if w not in hide)] or None
                p["faces"] = p["faces"] or more.get("faces", False)
        seen_as = stamp(asset.covers) if asset is not None and asset.covers else None
        folder = projects_dir() / st.doc.id if st else None
        tr = tx.load(st.doc, asset.id) if st and asset else None
        # tools that read the transcript run again after any correction to it, however long the recording
        needs_tr = _digest(tr) if tr and tool.id in ("diarize", "translate_transcript", "find_fillers", "find_retakes", "find_highlights", "active_speaker", "reframe_path") else ""
        key = hashlib.sha1(json.dumps([tool.id, _tool_code(tool.fn.__module__), p, asset.path if asset else None, asset.mtime if asset else None, needs_tr, *([seen_as] if seen_as else [])], sort_keys=True, default=str).encode()).hexdigest()[:24]
        sides: dict[str, Any] = {}
        if folder and asset:
            sides = {f.stem: json.loads(f.read_text()) for f in (folder / "analysis" / asset.id).glob("*.json") if f.stem != tool.id}
        d, out = _cached(cache_dir("tools"), key, sides) if tool.cached else (None, cache_dir("tools") / key)
        if d is not None:
            res = Result(data=d["data"], assets=[NewAsset(**a) for a in d["assets"]], sidecar=d["sidecar"], tracks=d["tracks"], transcript=d["transcript"], use=d["use"])
        else:
            seen = _Seen(sides)
            job = Job(out=out, on_progress=lambda f, m: self.update(j, f, m), is_cancelled=j.cancel.is_set, transcript=tr, analysis=seen)
            res = tool.fn(job, asset, p)
        if d is None and tool.cached:
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps({"read": seen.read, "data": res.data, "assets": [vars(a) for a in res.assets], "sidecar": res.sidecar, "tracks": res.tracks, "transcript": res.transcript, "use": res.use}, default=_plain))
        data = dict(res.data)
        if st:
            made = []
            old: list[Path] = []
            with st.edit(f"{tool.id} on {asset.name if asset else 'project'}") as doc:
                for a in res.assets:
                    same = next((q for q in doc.assets.values() if q.path == a.path), None)
                    if same is None:
                        same = probe(a.path)
                        same.name, same.tags = a.name, [a.role, tool.id]
                        if asset:
                            same.derived_from, same.same_view, same.moment = asset.id, a.same, a.at
                            same.drawn = [mark(c) for c in asset.covers]
                            if a.same and a.at is None:
                                same.covers, same.private = [c.model_copy(deep=True) for c in asset.covers], dict(asset.private)
                        if a.kind:
                            same.kind = a.kind  # type: ignore[assignment]
                        doc.assets[same.id] = same
                    made.append({"asset": same.id, "role": a.role, "name": same.name, "duration": round(same.duration, 2)})
                    if res.transcript and a.role in ("voice",):
                        tx.save(doc, same.id, res.transcript)
                if asset and res.covers is not None:
                    from ..core.model import Cover
                    from ..ops.private import outdated, put

                    said, renamed = put(doc, doc.assets[asset.id], [Cover(**c) for c in res.covers], res.private, [Cover(paths=q) for q in res.open])
                    data |= said
                    data["covered"] = {k: [renamed.get(q.split()[0], q.split()[0]) + q[len(q.split()[0]) :] for q in v] for k, v in data.get("covered", {}).items()}
                    old = outdated(doc, asset)
                ids = []
                for t in res.tracks:
                    tid = new_id("mt")
                    doc.tracks_data[tid] = {**t, "asset": asset.id if asset else None}
                    ids.append({"track": tid, "name": t.get("name", "")})
                if ids:
                    data["tracks"] = ids
            for f in old:  # what was read or drawn before these covers
                f.unlink(missing_ok=True)
            if made:
                data["new_assets"] = made
            if asset and folder:
                if res.sidecar is not None:
                    f = folder / "analysis" / asset.id / f"{tool.id}.json"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(res.sidecar, default=_plain))
                if res.transcript and not any(a.role == "voice" for a in res.assets):
                    from ..ops.words import kept

                    with kept(st, f"{tool.id}: tied edits follow") as after:
                        tx.save(st.doc, asset.id, res.transcript, res.transcript.get("lang") if res.transcript.get("translated_from") else None)
                    data |= after
            self.emit(type="project", project=st.doc.id, rev=st.rev)
        if res.use:
            data["how_to_use"] = res.use
        if res.pictures:
            data["_pictures"] = res.pictures
        return data


class _Seen(dict[str, Any]):
    """Earlier analysis handed to a tool. Remembers which parts were looked at, so a result is reused only while those are unchanged."""

    def __init__(self, d: dict[str, Any]):
        super().__init__(d)
        self.read: dict[str, str | None] = {}

    def _note(self, k: str) -> None:
        self.read[k] = _digest(super().get(k))

    def get(self, k: str, default: Any = None) -> Any:
        self._note(k)
        return super().get(k, default)

    def __getitem__(self, k: str) -> Any:
        self._note(k)
        return super().__getitem__(k)

    def __contains__(self, k: object) -> bool:
        self._note(str(k))
        return super().__contains__(k)


def _digest(v: Any) -> str | None:
    return None if v is None else hashlib.sha1(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest()[:16]


@lru_cache(64)
def _tool_code(module: str) -> str:
    """Changes when the tool or the helpers beside it change, so a fixed tool never hands out results from before the fix."""
    f = Path(importlib.import_module(module).__file__ or "")
    family, helper = {"tools_speech": ("_speech_", "fw-audio"), "tools_audio": ("_speech_", "fw-audio"), "tools_story": ("_story_", "fw-audio"), "tools_musicgen": ("_music_", "fw-audio")}.get(f.stem, ("_vision_", "fw-vision"))
    fs = [f, *sorted(f.parent.glob(f"{family}*.py"))]
    from ..core.paths import REPO

    # the helper by its Swift sources: rebuilding the same code on another Mac changes the binary but not the results
    src = REPO / "swift" / ("audio" if helper == "fw-audio" else "vision") / "Sources"
    fs += sorted(src.rglob("*.swift")) if src.exists() else []
    return hashlib.sha1(b"".join(q.read_bytes() for q in fs)).hexdigest()[:12]


def _cached(root: Path, key: str, sides: dict[str, Any]) -> tuple[dict[str, Any] | None, Path]:
    """(stored result, folder), or (None, a fresh folder) when nothing stored fits the analysis as it is now."""
    i = 0
    while (out := root / (key if i == 0 else f"{key}-{i}")).joinpath("result.json").exists():
        d = json.loads((out / "result.json").read_text())
        if all(_digest(sides.get(k)) == v for k, v in d.get("read", {}).items()) and all(Path(a["path"]).exists() for a in d["assets"]):
            return d, out
        i += 1
    return None, out


def _plain(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def jpeg(a: np.ndarray, quality: int = 82) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    im = Image.fromarray(np.ascontiguousarray(a[..., :3]))
    im.save(b, "JPEG", quality=quality, subsampling=0)
    return b.getvalue()


def png(a: np.ndarray) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(b, "PNG")
    return b.getvalue()
