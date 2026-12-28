"""A timeline on paper: edits run as they do in the engine, but its media do not exist and nothing is drawn. For tests of where clips go."""

from __future__ import annotations

import json
from itertools import count
from pathlib import Path
from typing import Any

from framewright.core import timeline as tl
from framewright.core import transcript as tx
from framewright.core.anim import EvalCtx
from framewright.core.errors import UserError
from framewright.core.model import Asset, Clip, Project, Sequence, Track
from framewright.core.paths import projects_dir
from framewright.ops.registry import Ed, run_op
from framewright.ops.words import catch_up, whereabouts
from framewright.render.compositor import Renderer

_n = count(1)


def asset(id: str, kind: str = "video", w: int = 1920, h: int = 1080, seconds: float = 60.0, sound: bool = False, tags: list[str] | None = None) -> Asset:
    return Asset(id=id, kind=kind, path=f"/nowhere/{id}", name=id, duration=seconds, width=w, height=h, fps=30.0, has_audio=sound, tags=tags or [])  # type: ignore[arg-type]


class Paper:
    def __init__(self, w: int = 1920, h: int = 1080):
        tracks = [Track(id="v1", name="Main"), Track(id="v2", name="Overlay"), Track(id="v3", name="Titles"), Track(id="vo", type="audio", name="Voice", bus="dialogue"), Track(id="a1", type="audio", name="Music", bus="music")]
        self.doc = Project(id=f"paper-{next(_n)}", name="paper", active="main", sequences={"main": Sequence(id="main", width=w, height=h, fps=30, tracks=tracks)})
        self.media(asset("film"), asset("film2"), asset("shot1", "image"), asset("shot2", "image"), asset("shot3", "image"), asset("tall", w=1170, h=2532), asset("tall2", w=1080, h=1920), asset("voice", "audio", 0, 0, 30, True, ["voice"]))
        self.warnings: list[str] = []
        self.followed: dict[str, Any] = {}

    def media(self, *made: Asset) -> None:
        self.doc.assets.update({a.id: a for a in made})

    def says(self, asset: str, *words: tuple[str, float]) -> None:
        tx.save(self.doc, asset, {"lang": "en", "words": [{"t0": t, "t1": t + 0.3, "text": w} for w, t in words]})

    def knows(self, asset: str, tool: str, data: dict[str, Any]) -> None:
        f = projects_dir() / self.doc.id / "analysis" / asset / f"{tool}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))

    def edit(self, *ops: dict[str, Any], sequence: str | None = None) -> list[Any]:
        """One call of the tool ``edit``."""
        from framewright.server.tools import _refs

        keep, tied, out = self.doc.model_dump_json(), whereabouts(self.doc), []
        self.warnings = []
        last: list[Any] = []
        rides: dict[str, float | None] = {}
        files: dict[Path, str | None] = {}
        try:
            for o in ops:
                ed = Ed(self.doc, self.doc.seq(sequence), last=last, files=files, rides=rides)
                out.append(run_op(ed, _refs(o, out)))
                self.warnings += ed.warnings
            for do in last:
                do(Ed(self.doc, self.doc.seq(sequence)))
            self.followed, said = catch_up(self.doc, tied)
            self.warnings += said
            if bad := tl.validate(self.doc):
                raise AssertionError(bad)
        except UserError:
            self.doc = Project.model_validate_json(keep)
            raise
        for f, text in files.items():
            f.unlink(missing_ok=True) if text is None else f.write_text(text)
        self.doc = Project.model_validate_json(self.doc.model_dump_json())
        return out

    def seq(self, sequence: str | None = None) -> Sequence:
        return self.doc.seq(sequence)

    def all(self, name: str, sequence: str | None = None) -> list[Clip]:
        """Every clip with this name, in order: the pieces of one that was cut."""
        return sorted((c for t in self.seq(sequence).tracks for c in t.clips if c.name == name), key=lambda c: c.start)

    def clip(self, name: str, sequence: str | None = None) -> Clip:
        [c] = self.all(name, sequence)
        return c

    def at(self, name: str, sequence: str | None = None) -> list[tuple[float, float]]:
        return [(round(c.start, 2), round(c.end, 2)) for c in self.all(name, sequence)]

    def track(self, name: str) -> str:
        return next(t.id for t in self.seq().tracks for c in t.clips if c.name == name)

    def sel(self, ref: str) -> list[tuple[Track, Clip]]:
        return Ed(self.doc, self.seq()).select(ref)

    def drawn(self, name: str, t: float) -> tuple[float, float, float]:
        """Where something that follows a clip is drawn at a time: x, y, and how much of it shows."""
        [c] = [q for q in self.all(name) if q.start <= t < q.end]
        r, s = Renderer(None, self.doc, readers=1), self.seq()  # type: ignore[arg-type]
        x, y, _, _, seen = r.anchor(s, c, EvalCtx(t=t - c.start, dur=c.duration, T=t, fps=s.fps, w=s.width, h=s.height))
        return round(x), round(y), round(seen, 2)


def shots(*names: str, track: str = "v2", each: float = 3, asset: str = "film") -> list[dict[str, Any]]:
    """Shots back to back, every one another part of a film."""
    return [{"op": "add", "asset": asset, "track": track, "at": each * i, "src_in": 10 * i, "duration": each, "name": n} for i, n in enumerate(names)]


def colour(name: str, at: float, duration: float, track: str = "v1") -> dict[str, Any]:
    return {"op": "add", "gradient": {"colors": ["#222244", "#8866ff"]}, "track": track, "at": at, "duration": duration, "name": name}


def dot(host: str, at: float, duration: float = 1.0, name: str = "dot", point: tuple[float, float] = (0.2, 0.2), **k: Any) -> dict[str, Any]:
    """A mark on a point of another clip's picture."""
    return {"op": "add", "shape": {"shape": "ellipse"}, "track": "v3", "at": at, "duration": duration, "name": name, "follow": {"clip": host, "point": list(point), "inside": True}, **k}
