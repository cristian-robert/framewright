"""Hosting of installed VST3 and Audio Unit effects."""

from __future__ import annotations

import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pedalboard as pb

from ..core.errors import UserError
from .fx_eq import parse_list
from .registry import P, fx

FOLDERS = {
    "vst3": ["/Library/Audio/Plug-Ins/VST3", "~/Library/Audio/Plug-Ins/VST3", "/usr/lib/vst3", "~/.vst3", "C:/Program Files/Common Files/VST3"],
    "au": ["/Library/Audio/Plug-Ins/Components", "~/Library/Audio/Plug-Ins/Components"],
}  # fmt: skip
_lock = threading.Lock()


def installed_plugins() -> list[dict[str, str]]:
    """Every VST3 and Audio Unit found in the usual folders: name, format, path."""
    out = []
    for kind, dirs in FOLDERS.items():
        for d in dirs:
            root = Path(d).expanduser()
            if root.is_dir():
                pattern = "*.vst3" if kind == "vst3" else "*.component"
                out += [{"name": f.stem, "format": kind, "path": str(f)} for f in sorted(root.rglob(pattern)) if ".vst3/" not in str(f.parent) + "/"]
    return out


def _find(ref: str, kind: str) -> str:
    """Accept a full path or just the plugin's name."""
    path = Path(ref).expanduser()
    if path.exists():
        return str(path)
    have = [p for p in installed_plugins() if p["format"] == kind]
    hits = [p for p in have if p["name"].lower() == ref.lower()] or [p for p in have if ref.lower() in p["name"].lower()]
    if hits:
        return hits[0]["path"]
    names = ", ".join(p["name"] for p in have[:20])
    raise UserError(f"No {kind.upper()} plugin at or called {ref!r}", f"Installed: {names}" if names else f"No {kind.upper()} plugins are installed in {', '.join(FOLDERS[kind][:2])}. The built-in effects need no plugins.")


@lru_cache(maxsize=16)
def _load(path: str, name: str) -> Any:
    try:
        return pb.load_plugin(path, plugin_name=name or None)
    except ValueError as e:  # a bundle with several plugins inside lists them in the message
        raise UserError(f"{Path(path).name} needs plugin_name: {str(e)[:600]}", "Set plugin_name to one of the names listed.") from None
    except ImportError as e:
        raise UserError(f"Could not load {Path(path).name}: {str(e)[:400]}", "It may be damaged, built for another processor, or need activation in its own installer first.") from None


def describe(path: str, kind: str = "vst3", name: str = "") -> dict[str, Any]:
    """Parameters of a plugin with their ranges and current values."""
    plug = _load(_find(path, kind), name)
    out = {}
    for k, v in plug.parameters.items():
        rng = getattr(v, "range", None)
        out[k] = {"value": getattr(plug, k), "min": rng[0] if rng else None, "max": rng[1] if rng else None, "label": getattr(v, "label", ""), "options": list(getattr(v, "valid_values", []))[:24]}
    return {"name": plug.name, "is_effect": plug.is_effect, "params": out}


def _host(kind: str, x: np.ndarray, sr: int, p: dict[str, Any]) -> np.ndarray:
    if not p["path"]:
        raise UserError(f"{kind}: set path to an installed plugin", "installed_plugins() lists what this computer has. The built-in effects need no plugins.")
    with _lock:  # plugin instances are not thread-safe
        plug = _load(_find(p["path"], kind), p["plugin_name"])
        if not plug.is_effect:
            raise UserError(f"{plug.name} is an instrument, not an effect", "Pick an effect plugin.")
        given = p["params"]
        if isinstance(given, str):
            given = (parse_list(given, f"{kind}.params", '{"mix": 50}') or [{}])[0]
        for k, v in (given or {}).items():
            if k not in plug.parameters:
                raise UserError(f"{plug.name} has no parameter {k!r}", f"Parameters: {', '.join(list(plug.parameters)[:40])}")
            try:
                setattr(plug, k, v)
            except (ValueError, TypeError) as e:
                raise UserError(f"{plug.name}.{k}: {str(e)[:300]}") from None
        plug.reset()
        y = plug.process(np.ascontiguousarray(x.T, np.float32), sr).T
    return np.repeat(y, 2, 1) if y.shape[1] == 1 else y[:, :2]


_PARAMS = {
    "path": P("", desc="full path of the plugin, or its name"), "plugin_name": P("", desc="which one, when a file holds several"),
    "params": P("", desc='settings by name as JSON, e.g. {"mix": 50, "bypass": false}'),
}  # fmt: skip


@fx("vst3", "VST3 plugin", "plugins", "Runs any installed VST3 effect", _PARAMS, tags="third party external host")
def vst3(x, sr, p, env):
    return _host("vst3", x, sr, p)


if sys.platform == "darwin":

    @fx("au", "Audio Unit plugin", "plugins", "Runs any installed Audio Unit effect (macOS)", _PARAMS, tags="audiounit third party external host apple")
    def au(x, sr, p, env):
        return _host("au", x, sr, p)
