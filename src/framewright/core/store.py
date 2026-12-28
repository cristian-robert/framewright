"""Projects on disk: atomic saves, undo/redo, named snapshots."""

from __future__ import annotations

import contextlib
import datetime as dt
import gzip
import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .errors import UserError
from .model import VIDEO_FONT, Project, Sequence, Track, explain
from .paths import projects_dir

MAX_HISTORY = 200


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "project"


def _read(f: Path) -> str | None:
    return f.read_text() if f.exists() else None


def _write(files: dict[Path, str | None]) -> None:
    """Give files this content; None takes one away."""
    for f, text in files.items():
        if text is None:
            f.unlink(missing_ok=True)
        elif text != _read(f):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text)


class ProjectStore:
    """One open project. All mutation goes through ``edit`` so every change is undoable."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.RLock()
        self.rev = 0
        self.doc = self._load()
        self._mtime = self.file.stat().st_mtime
        self._beside: dict[Path, str | None] = {}  # files the running edit writes, and what they held before

    @property
    def file(self) -> Path:
        return self.folder / "project.json"

    @property
    def hist(self) -> Path:
        p = self.folder / "history"
        p.mkdir(exist_ok=True)
        return p

    def _load(self) -> Project:
        try:
            return Project.model_validate_json(self.file.read_text())
        except ValidationError as e:
            raise UserError(f"{self.file} is not a valid project: {explain(e)}") from None

    def refresh(self) -> None:
        """Pick up edits made directly to project.json."""
        with self.lock:
            m = self.file.stat().st_mtime
            if m != self._mtime:
                before = self.dump()
                doc = self._load()
                self.doc = doc
                self._mtime = m
                self.rev += 1
                self._push(before, "edited project.json directly")

    def dump(self) -> str:
        return self.doc.model_dump_json()

    def _save(self) -> None:
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.doc.model_dump(mode="json", exclude_defaults=True), indent=1, ensure_ascii=False))
        os.replace(tmp, self.file)
        self._mtime = self.file.stat().st_mtime

    # ---- history

    def _index(self) -> dict[str, Any]:
        f = self.hist / "index.json"
        return json.loads(f.read_text()) if f.exists() else {"undo": [], "redo": [], "n": 0}

    def _write_index(self, ix: dict[str, Any]) -> None:
        (self.hist / "index.json").write_text(json.dumps(ix))

    def _blob(self, ix: dict[str, Any], data: str) -> str:
        ix["n"] += 1
        name = f"{ix['n']:06d}.json.gz"
        (self.hist / name).write_bytes(gzip.compress(data.encode(), 3))
        return name

    def _push(self, before: str, label: str, beside: dict[Path, str | None] | None = None) -> None:
        ix = self._index()
        ix["undo"].append({"file": self._blob(ix, before), "label": label, "at": dt.datetime.now().isoformat(timespec="seconds"), **self._files(ix, beside)})
        for r in ix["redo"]:
            self._forget(r)
        ix["redo"] = []
        while len(ix["undo"]) > MAX_HISTORY:
            self._forget(ix["undo"].pop(0))
        self._write_index(ix)

    def _files(self, ix: dict[str, Any], beside: dict[Path, str | None] | None) -> dict[str, str]:
        """For the history: what the files held before, and what they hold now."""
        if not beside:
            return {}
        return {"beside": self._blob(ix, json.dumps({str(f.relative_to(self.folder)): [t, _read(f)] for f, t in beside.items()}))}

    def _forget(self, item: dict[str, Any]) -> None:
        for k in ("file", "beside"):
            if item.get(k):
                (self.hist / item[k]).unlink(missing_ok=True)

    def beside(self, f: Path) -> None:
        """The running edit is about to write this file in the project's folder: an error, an undo and a redo then bring it back like the project itself."""
        self._beside.setdefault(self.folder / f.relative_to(self.folder), _read(f))

    @contextlib.contextmanager
    def edit(self, label: str):
        """Atomic change: on any error the document is exactly as it was."""
        with self.lock:
            self.refresh()
            before = self.dump()
            self._beside = {}
            try:
                yield self.doc
                self.doc = Project.model_validate_json(self.dump())
            except ValidationError as e:
                self.doc = Project.model_validate_json(before)
                _write(self._beside)
                raise UserError(f"Invalid edit: {explain(e)}") from None
            except BaseException:
                self.doc = Project.model_validate_json(before)
                _write(self._beside)
                raise
            written = {f: t for f, t in self._beside.items() if t != _read(f)}
            if self.dump() != before or written:
                self._push(before, label, written)
                self.rev += 1
                self._save()

    def undo(self, steps: int = 1) -> list[str]:
        return self._travel("undo", "redo", steps)

    def redo(self, steps: int = 1) -> list[str]:
        return self._travel("redo", "undo", steps)

    def _travel(self, src: str, dst: str, steps: int) -> list[str]:
        with self.lock:
            ix = self._index()
            done = []
            for _ in range(max(1, steps)):
                if not ix[src]:
                    break
                item = ix[src].pop()
                now = self.dump()
                self.doc = Project.model_validate_json(gzip.decompress((self.hist / item["file"]).read_bytes()))
                was = json.loads(gzip.decompress((self.hist / item["beside"]).read_bytes())) if item.get("beside") else {}
                stay = [f for f, (_, left) in was.items() if _read(self.folder / f) != left]  # corrected by somebody since: their words are not thrown away
                files = {self.folder / f: left for f, (_, left) in was.items() if f not in stay}
                _write({self.folder / f: t for f, (t, _) in was.items() if f not in stay})
                self._forget(item)
                ix[dst].append({"label": item["label"], "at": item["at"], "file": self._blob(ix, now), **self._files(ix, files)})
                done.append(item["label"] + (f" ({', '.join(stay)} was changed after it and stays)" if stay else ""))
            if done:
                self._write_index(ix)
                self.rev += 1
                self._save()
            return done

    def history(self, n: int = 20) -> list[dict[str, Any]]:
        return self._index()["undo"][-n:]

    def snapshot(self, name: str) -> Path:
        p = self.folder / "snapshots"
        p.mkdir(exist_ok=True)
        f = p / f"{slugify(name)}.json"
        f.write_text(self.dump())
        return f

    def snapshots(self) -> list[str]:
        p = self.folder / "snapshots"
        return sorted(f.stem for f in p.glob("*.json")) if p.exists() else []

    def restore(self, name: str) -> None:
        f = self.folder / "snapshots" / f"{slugify(name)}.json"
        if not f.exists():
            raise UserError(f"No snapshot {name!r}", f"Snapshots: {', '.join(self.snapshots()) or 'none'}")
        with self.lock:
            before = self.dump()
            doc = Project.model_validate_json(f.read_text())
            if doc.id != self.doc.id:  # taken before this copy of the project was made
                doc.id, doc.name = self.doc.id, self.doc.name
            self.doc = doc
            self._push(before, f"restore snapshot {name}")
            self.rev += 1
            self._save()


class Library:
    """All projects, with one kept open per id."""

    def __init__(self, root: Path | None = None):
        self.root = root or projects_dir()
        self.open: dict[str, ProjectStore] = {}
        self.lock = threading.RLock()

    def create(self, name: str, width: int = 1920, height: int = 1080, fps: float | None = 30, kind: str = "video", background: str = "#000000") -> ProjectStore:
        base = slugify(name)
        pid, n = base, 2
        while (self.root / pid).exists():
            pid, n = f"{base}-{n}", n + 1
        folder = self.root / pid
        folder.mkdir(parents=True)
        tracks = [Track(id="v1", name="Main"), Track(id="v2", name="Overlay")]
        if kind == "video":
            tracks.append(Track(id="a1", type="audio", name="Music", bus="music"))
        else:
            tracks = [Track(id="v1", name="Layers")]
        seq = Sequence(id="main", name="Main", width=width, height=height, fps=fps or 30, own_rate=fps is not None or kind != "video", background=background, tracks=tracks)
        doc = Project(id=pid, name=name, kind=kind, created=dt.datetime.now().isoformat(timespec="seconds"), active="main", sequences={"main": seq}, font=VIDEO_FONT if kind == "video" else None)  # type: ignore[arg-type]
        (folder / "project.json").write_text(json.dumps(doc.model_dump(mode="json", exclude_defaults=True), indent=1))
        return self.get(pid)

    def get(self, pid: str) -> ProjectStore:
        with self.lock:
            if pid not in self.open:
                folder = self.root / pid
                if not (folder / "project.json").exists():
                    cands = [p.parent.name for p in self.root.glob("*/project.json")]
                    match = [c for c in cands if c.startswith(slugify(pid))]
                    if len(match) != 1:
                        raise UserError(f"No project {pid!r}", f"Projects: {', '.join(sorted(cands)[:30]) or 'none yet; create one with project_create'}")
                    return self.get(match[0])
                self.open[pid] = ProjectStore(folder)
            st = self.open[pid]
            st.refresh()
            return st

    def list(self) -> list[dict[str, Any]]:
        out = []
        for f in sorted(self.root.glob("*/project.json"), key=lambda p: -p.stat().st_mtime):
            try:
                d = json.loads(f.read_text())
                out.append({"id": d["id"], "name": d["name"], "kind": d.get("kind", "video"), "modified": dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="minutes")})
            except (json.JSONDecodeError, KeyError):
                continue
        return out

    def duplicate(self, pid: str, name: str) -> ProjectStore:
        src = self.get(pid)
        base = slugify(name)
        nid, n = base, 2
        while (self.root / nid).exists():
            nid, n = f"{base}-{n}", n + 1
        (self.root / nid).mkdir()
        doc = src.doc.model_copy(deep=True)
        doc.id, doc.name = nid, name
        (self.root / nid / "project.json").write_text(json.dumps(doc.model_dump(mode="json", exclude_defaults=True), indent=1))
        return self.get(nid)

    def delete(self, pid: str) -> Path:
        """Move to the projects trash; nothing is erased."""
        st = self.get(pid)
        trash = self.root.parent / "trash"
        trash.mkdir(exist_ok=True)
        dest = trash / f"{pid}-{dt.datetime.now():%Y%m%d%H%M%S}"
        shutil.move(st.folder, dest)
        self.open.pop(pid, None)
        return dest
