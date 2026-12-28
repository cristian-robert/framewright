"""The tools behind store pictures, series of stills and PDF files: they connect projects and jobs with what stills/ draws."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core import places
from ..core.errors import UserError
from ..core.model import Asset, Project
from ..core.store import ProjectStore
from ..media.shown import file, on_disk, shown
from . import visual as vis
from .engine import Engine, JobState, jpeg


def importer(eng: Engine, st: ProjectStore) -> Any:
    """Files named in a call become assets of the project, once."""

    def add(p: Path) -> Asset:
        from .tools import _attach

        a = next((q for q in st.doc.assets.values() if q.path == str(p.resolve())), None) or _attach(st, [p.resolve()], [])[0]
        eng.emit(type="project", project=st.doc.id, rev=st.rev)
        return a

    return add


def _file(st: ProjectStore | None, v: Any, what: str) -> Path:
    """An asset of the project or a file on the disk."""
    p = Path(str(v)).expanduser()
    if st and (str(v) in st.doc.assets or any(a.name == str(v) for a in st.doc.assets.values())):
        return Path(file(shown(st.doc, st.doc.asset(str(v)))))
    if not p.is_file():
        raise UserError(f"{what}: {v} is neither a file nor an asset", "Give a full path" if st is None else f"Assets: {', '.join(list(st.doc.assets)[:12]) or 'none'}")
    return Path(file(on_disk(st.doc, p))) if st else p


def store(
    eng: Engine, what: str, project: str | None, screens: list[Any] | None, design: str, languages: list[str] | None, sizes: list[str] | None, mark: str | None, input: str | None, output: str | None, options: dict[str, Any], wait: float,
) -> tuple[Any, list[tuple[bytes, str]]]:  # fmt: skip
    from ..stills import board, icons, inspect
    from ..stills import store as shots

    given = {"screens": screens, "languages": languages, "sizes": sizes, "mark": mark, "input": input, "output": output, "options": options}
    takes = {"screenshots": {"screens", "languages", "sizes", "output", "options"}, "icons": {"mark", "output", "options"}, "check": {"input", "languages"}, "sizes": {"sizes"}}[what]
    if stray := [k for k, v in given.items() if v and k not in takes]:
        raise UserError(f"store(what={what!r}) has no use for {', '.join(stray)}", f"It takes {', '.join(sorted(takes))}" + (", project, design" if what == "screenshots" else ""))
    if what == "sizes":
        if sizes:
            return {"places": [places.place(q).line() for q in sizes]}, []
        return {"places": places.table(), "note": "Numbers read on the official pages on " + places.READ + "; what is marked UNCONFIRMED was not, and never blocks an export"}, []
    st = eng.store(project) if project else None
    if what == "check":
        if not input:
            raise UserError("Name the folder to check", 'store(what="check", input="/path/to/app/fastlane")')
        r = eng.wait(eng.submit("check", f"check {input}", lambda j: inspect.check_folder(Path(input), languages), light=True), wait)
        return r, []
    if what == "icons":
        m = mark or (st.doc.brand.get("logo") if st else None)
        if not m:
            raise UserError("Icons need a mark", 'mark="logo.svg" (a file or an asset): SVG is best, or a PNG of 1024 px with a transparent background')
        path = _file(st, m, "mark")
        if output is None and st is None:
            raise UserError("Name an output folder, or a project whose exports folder takes the icons", 'output="/path/to/icons"')
        folder = Path(output).expanduser() if output else st.folder / "exports" / "icons"  # type: ignore[union-attr]
        if folder.suffix:
            raise UserError("Icons are many files: give a folder as output")
        r = eng.wait(eng.submit("icons", f"app icons from {path.name}", lambda j: icons.make(path, folder, options, st.doc.brand.get("colors") if st else None, lambda v: _file(st, v, "options")), st.doc.id if st else None), wait)
        return r, [(board.fitted(r["preview"], 1500), "image/jpeg")] if isinstance(r, dict) and r.get("preview") else []
    if st is None:
        raise UserError("Store screenshots need a project", "project_create, then media_import the screenshots or take them with record")
    folder = Path(output).expanduser() if output else st.folder / "exports" / "store"
    if folder.suffix:
        raise UserError("Store screenshots are many files: give a folder as output")
    add = importer(eng, st)

    def go(j: JobState) -> Any:
        r = shots.make(st.doc, folder, screens, design, languages, sizes, options, add, lambda f, m: eng.update(j, f, m), j.cancel.is_set)
        eng.emit(type="export", project=st.doc.id, path=r["folder"])
        return r

    r = eng.wait(eng.submit("store", f"store screenshots of {st.doc.name}", go, st.doc.id, heavy=True), wait)
    return r, [(board.fitted(r["contact_sheet"]), "image/jpeg")] if isinstance(r, dict) and r.get("contact_sheet") else []


# --------------------------------------------------------------------------- many stills, and PDF files


def series(
    eng: Engine, st: ProjectStore, path: str | None, time: Any, sequences: list[str] | str | None, template: str | None, rows: Any, sizes: list[str] | None, pictures: list[str] | None, quality: int, transparent: bool, dpi: int | None, max_mb: float | None, wait: float,
) -> tuple[Any, list[tuple[bytes, str]]]:  # fmt: skip
    """One picture for each sequence or row (and size), or all of them as the pages of one PDF."""
    from ..stills import board, series as ser

    as_pdf = bool(path and path.lower().endswith(".pdf"))
    if pictures and not as_pdf:
        raise UserError("pictures are the pages of a PDF", 'Name a file that ends in .pdf; to convert pictures use photo(input=[...], edits=[{"do":"sizes",...}])')
    if pictures and (sequences or template):
        raise UserError("Give pictures, or sequences, or a template with rows, not several of them", "Pages can be mixed by adding the pictures to sequences")
    if as_pdf and transparent:
        raise UserError("A PDF page is not transparent here", "Leave transparent out, or write PNG files")
    folder = st.folder / "exports" / "stills"
    seen: list[np.ndarray] = []

    def small(a: np.ndarray) -> np.ndarray:
        return vis.over_checker(vis.fit(np.ascontiguousarray(a), 640, 640))[..., :3]

    def finish(r: dict[str, Any], names: list[str]) -> dict[str, Any]:
        if len(seen) > 1:
            f = eng_cache(st) / "stills-sheet.jpg"
            board.board([(n, [a], False) for n, a in zip(names, seen)], f, tall=300, flat=200)
            r["_sheet"] = str(f)
        elif seen:
            f = eng_cache(st) / "stills-sheet.jpg"
            f.write_bytes(jpeg(np.dstack([seen[0], np.full(seen[0].shape[:2], 255, np.uint8)]), 86))
            r["_sheet"] = str(f)
        return r

    def go(j: JobState) -> Any:
        if pictures:
            return finish(_pdf_of_pictures(st, pictures, Path(str(path)).expanduser(), dpi, max_mb, quality, seen, small), [f"page {i + 1}" for i in range(len(pictures))])
        doc, stills, notes = ser.plan(st.doc, sequences, template, rows, sizes, time, path or "")
        if as_pdf:
            return finish(_pdf_of_stills(eng, doc, stills, Path(str(path)).expanduser(), dpi, max_mb, quality, seen, small, j, notes), [f"page {i + 1}" for i in range(len(stills))])
        files = ser.names(stills, doc, _pattern(path), Path(path).expanduser() if path and _pattern(path) is None else folder)
        from ..core.written import keep_sources, key

        for f in files:
            keep_sources(st.doc, f)
        pattern = _pattern(path)
        named = bool(pattern and "{" not in pattern and len(files) == 1 and files[0] == Path(pattern).expanduser())
        taken = {key(f) for f in files}
        out = []
        for i, (s, f) in enumerate(zip(stills, files)):
            if j.cancel.is_set():
                raise UserError("Cancelled")
            eng.update(j, i / len(stills), f.name)
            a = eng.frames(doc, s.seq, [s.time], None, transparent=transparent)[0]
            f.parent.mkdir(parents=True, exist_ok=True)
            out.append(ser.write(a, f, s, quality, max_mb, dpi, named, taken))
            if len(seen) < 60:
                seen.append(small(a))
        eng.emit(type="export", project=st.doc.id, path=str(files[0].parent))
        refused = [f"{Path(q['path']).name}: {'; '.join(q.pop('refused'))}" for q in out if q.get("refused")]
        return finish({"pictures": len(out), "files": out[:80], **({"more_files": len(out) - 80} if len(out) > 80 else {}), **({"refused_by_the_place": refused} if refused else {}), **({"notes": notes[:20]} if notes else {})}, [f.stem if not s.size else f"{f.parent.name}/{f.stem}" for f, s in zip(files, stills)])

    r = eng.wait(eng.submit("stills", f"stills of {st.doc.name}", go, st.doc.id, heavy=True), wait)
    sheet = r.pop("_sheet", None) if isinstance(r, dict) else None
    return r, [(board.fitted(sheet), "image/jpeg")] if sheet else []


def eng_cache(st: ProjectStore) -> Path:
    f = st.folder / "cache"
    f.mkdir(exist_ok=True)
    return f


def _pattern(path: str | None) -> str | None:
    """The part of a path that names files: with fields or an ending. A plain folder is no pattern."""
    if not path:
        return None
    return path if "{" in path or Path(path).suffix else None


def _pdf_of_stills(eng: Engine, doc: Project, stills: list[Any], path: Path, dpi: int | None, max_mb: float | None, quality: int, seen: list[np.ndarray], small: Any, j: JobState, notes: list[str]) -> dict[str, Any]:
    from ..stills import pdf

    pages = []
    for i, s in enumerate(stills):
        if j.cancel.is_set():
            raise UserError("Cancelled")
        eng.update(j, i / len(stills), f"page {i + 1}")
        q = doc.sequences[s.seq]
        pages.append(pdf.page(eng.frames, doc, q, s.time))
        if len(seen) < 60:
            seen.append(small(eng.frames(doc, s.seq, [s.time], 640)[0]))
    r = pdf.save(pages, path, title=doc.name, dpi=dpi or _dpi(pages[0].w, pages[0].h), max_mb=max_mb, quality=quality)
    return {**r, **_uneven(pages), **({"notes": notes[:20]} if notes else {})}


def _pdf_of_pictures(st: ProjectStore, pictures: list[str], path: Path, dpi: int | None, max_mb: float | None, quality: int, seen: list[np.ndarray], small: Any) -> dict[str, Any]:
    from ..stills import pdf
    from ..stills.store import load

    pages = []
    for v in pictures:
        a = load(_file(st, v, "pictures"))
        f = a.astype(np.float32) / 255
        rgb = ((f[..., :3] * f[..., 3:] + (1 - f[..., 3:])) * 255 + 0.5).astype(np.uint8)
        pages.append(pdf.Page(a.shape[1], a.shape[0], np.ascontiguousarray(rgb)))
        seen.append(small(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])))
    return {**pdf.save(pages, path, title=st.doc.name, dpi=dpi or _dpi(pages[0].w, pages[0].h), max_mb=max_mb, quality=quality), **_uneven(pages)}


def _dpi(w: int, h: int) -> float:
    """A4 at 300 dpi prints as A4; everything else is a page for the screen."""
    return 300 if abs(max(w, h) / 3508 - 1) < 0.01 and abs(min(w, h) / 2480 - 1) < 0.01 else 72


def _uneven(pages: list[Any]) -> dict[str, Any]:
    shapes = sorted({f"{p.w}x{p.h}" for p in pages})
    return {"warnings": [f"The pages have different sizes ({', '.join(shapes)}); LinkedIn wants one size for all"]} if len(shapes) > 1 else {}
