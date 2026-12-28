"""Media tools: long-running analysis and processing that work on one asset.

    @tool("scene_detect", "video", "Find cuts", {"threshold": P(0.3, 0, 1)}, returns="cut times")
    def scene_detect(job: Job, asset: Asset, p: dict) -> Result: ...

The asset it gets comes from media/shown.py: its frames have their private places covered, and so have the files made from them. A tool that
only measures may ask for the bare file with bare="why".

A tool never edits the project. It returns new files, data for the agent, sidecar analysis and motion tracks;
the job runner stores them. Results are cached by (tool, file, parameters), so tools must be deterministic.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..audio.registry import P
from ..core.errors import UserError
from ..core.model import Asset

__all__ = ["Job", "NewAsset", "P", "Result", "Tool", "check_params", "get", "tool", "tools"]


class Cancelled(Exception):
    pass


@dataclass
class Job:
    """Progress and scratch space for one run."""

    out: Path  # folder for the files this run creates (kept, content-addressed)
    on_progress: Callable[[float, str], None] = lambda f, m: None
    is_cancelled: Callable[[], bool] = lambda: False
    transcript: dict[str, Any] | None = None  # the asset's transcript when one exists
    analysis: dict[str, Any] = field(default_factory=dict)  # earlier sidecar results of this asset, by tool id

    def progress(self, frac: float, msg: str = "") -> None:
        if self.is_cancelled():
            raise Cancelled
        self.on_progress(max(0.0, min(1.0, frac)), msg)

    def file(self, name: str) -> str:
        self.out.mkdir(parents=True, exist_ok=True)
        return str(self.out / name)


@dataclass
class NewAsset:
    path: str
    name: str
    role: str = "media"  # media | matte | depth | stem | voice | music
    kind: str | None = None  # override the probed kind, e.g. "matte"
    same: bool = False  # everything in it is where and when it was: covers of private places then hold for both files
    at: float | None = None  # a picture out of a film: the second it shows


@dataclass
class Result:
    data: dict[str, Any] = field(default_factory=dict)  # short, goes back to the agent
    assets: list[NewAsset] = field(default_factory=list)
    sidecar: Any = None  # full analysis, stored as analysis/<asset>/<tool>.json
    tracks: list[dict[str, Any]] = field(default_factory=list)  # {name, t:[...], x:[...], y:[...], scale:[...], rotation:[...], w:[...], h:[...], ref_t}
    transcript: dict[str, Any] | None = None
    covers: list[dict[str, Any]] | None = None  # private places of the asset, see core.model.Cover; they join the ones found before
    private: dict[str, Any] = field(default_factory=dict)  # what was looked for
    open: list[list[list[list[float]]]] = field(default_factory=list)  # paths of places the caller wants to see again, by their words
    pictures: list[str] = field(default_factory=list)  # JPEG files the agent should see with the answer
    use: str = ""  # one line: how to apply the result on the timeline


@dataclass
class Tool:
    id: str
    kind: str  # video | image | audio | any | none, comma separated
    desc: str
    params: dict[str, dict[str, Any]]
    fn: Callable[[Job, Asset | None, dict[str, Any]], Result]
    returns: str = ""
    models: tuple[str, ...] = ()
    category: str = "analysis"
    cached: bool = True  # False: runs every time, because its answer depends on more than the file and the parameters
    bare: str = ""  # why it reads the file without the covers of private places; such a tool gives out no picture and no words from it

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "for": self.kind, "category": self.category, "desc": self.desc}

    def detail(self) -> dict[str, Any]:
        return {**self.summary(), "params": self.params, "returns": self.returns, "models": list(self.models)}


TOOLS: dict[str, Tool] = {}


def tool(id: str, kind: str, desc: str, params: dict[str, dict[str, Any]] | None = None, returns: str = "", models: tuple[str, ...] = (), category: str = "analysis", cached: bool = True, bare: str = "") -> Callable[[Any], Any]:
    def deco(fn: Any) -> Any:
        TOOLS[id] = Tool(id, kind, desc, params or {}, fn, returns, models, category, cached, bare)
        return fn

    return deco


_loaded = False


def tools() -> dict[str, Tool]:
    global _loaded
    if not _loaded:
        from .. import ai

        for m in pkgutil.iter_modules(ai.__path__):
            if m.name.startswith("tools_"):
                importlib.import_module(f"framewright.ai.{m.name}")
        _loaded = True
    return TOOLS


def get(tid: str) -> Tool:
    t = tools()
    if tid not in t:
        near = [k for k in t if any(w in k for w in tid.split("_") if len(w) > 2)]
        raise UserError(f"Unknown media tool {tid!r}", f"Close: {', '.join(near[:8]) or 'none'}. catalog(kind='media_tools') lists all {len(t)}.")
    return t[tid]


WORDS = ("query", "text", "prompt", "phrase")  # the same thing under the name the caller reached for


def check_params(t: Tool, given: dict[str, Any]) -> dict[str, Any]:
    mine = [k for k in WORDS if k in t.params]
    if len(mine) == 1 and mine[0] not in given and (other := [k for k in given if k in WORDS and k not in t.params]):
        given = {(mine[0] if k == other[0] else k): v for k, v in given.items()}
    bad = [k for k in given if k not in t.params]
    if bad:
        raise UserError(f"{t.id} has no parameter {', '.join(map(repr, bad))}", f"Parameters: {', '.join(t.params) or 'none'}")
    out = {k: v["default"] for k, v in t.params.items()} | given
    for k, v in out.items():
        if t.params[k].get("type") == "enum" and v not in t.params[k]["options"]:
            raise UserError(f"{t.id}.{k}: {v!r} is not an option", f"Options: {', '.join(t.params[k]['options'])}")
    return out
